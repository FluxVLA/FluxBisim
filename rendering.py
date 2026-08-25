# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Renderer configuration shared by Isaac Sim startup and camera creation."""

import os
from dataclasses import dataclass


def _read_int(environment, name, default, minimum, maximum):
    """Read a bounded integer from an environment mapping."""
    raw_value = environment.get(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if value < minimum or value > maximum:
        raise ValueError(f'{name} must be from {minimum} to {maximum}')
    return value


def _read_bool(environment, name, default):
    """Read a strict boolean from an environment mapping."""
    raw_value = environment.get(name, '1' if default else '0').lower()
    if raw_value in {'1', 'true', 'yes'}:
        return True
    if raw_value in {'0', 'false', 'no'}:
        return False
    raise ValueError(f'{name} must be 0/1, false/true, or no/yes')


def should_render_action(action_index, render_interval):
    """Return whether a zero-based action index is a scheduled render."""
    return (action_index + 1) % render_interval == 0


def validate_render_interval(chunk_size, render_interval, path_tracing,
                             realtime, headless, save_images):
    """Validate sparse rendering without importing Isaac Sim."""
    if render_interval < 1:
        raise ValueError('--render-interval must be positive')
    if render_interval > chunk_size:
        raise ValueError('--render-interval cannot exceed --chunk-size')
    if chunk_size % render_interval != 0:
        raise ValueError('--render-interval must divide --chunk-size')
    if render_interval > 1 and (
            not path_tracing or realtime or not headless or save_images):
        raise ValueError(
            'Sparse rendering requires fast headless Path Tracing with '
            'image saving disabled')


@dataclass(frozen=True)
class RendererConfig:
    """Renderer values that must be fixed before cameras are constructed."""

    mode: str = 'RaytracedLighting'
    path_tracing_spp: int = 4
    path_tracing_denoiser: bool = True
    path_tracing_warmup_frames: int = 8

    @classmethod
    def from_env(cls, environment=None):
        """Build a renderer configuration from FluxBisim environment flags."""
        environment = os.environ if environment is None else environment
        aliases = {
            'raytracedlighting': 'RaytracedLighting',
            'raytraced-lighting': 'RaytracedLighting',
            'realtime': 'RaytracedLighting',
            'rtx': 'RaytracedLighting',
            'pathtracing': 'PathTracing',
            'path-tracing': 'PathTracing',
            'pathtraced': 'PathTracing',
            'pt': 'PathTracing',
        }
        requested = environment.get(
            'FLUXBISIM_RENDERER', 'raytracedlighting').lower()
        if requested not in aliases:
            raise ValueError(
                'FLUXBISIM_RENDERER must be raytracedlighting or pathtracing')
        return cls(
            mode=aliases[requested],
            path_tracing_spp=_read_int(
                environment, 'FLUXBISIM_PT_SPP', 4, 1, 128),
            path_tracing_denoiser=_read_bool(
                environment, 'FLUXBISIM_PT_DENOISER', True),
            path_tracing_warmup_frames=_read_int(
                environment, 'FLUXBISIM_PT_WARMUP_FRAMES', 8, 1, 60),
        )

    @property
    def path_tracing(self):
        """Return whether the selected mode is Path Tracing."""
        return self.mode == 'PathTracing'

    def simulation_app_options(self, headless):
        """Return options consumed while constructing ``SimulationApp``."""
        options = {
            'headless': headless,
            'renderer': self.mode,
            'anti_aliasing': 0 if self.path_tracing else 3,
        }
        if self.path_tracing:
            options.update({
                'samples_per_pixel_per_frame': self.path_tracing_spp,
                'denoiser': self.path_tracing_denoiser,
                'max_bounces': 4,
                'max_specular_transmission_bounces': 6,
                'max_volume_bounces': 4,
                'extra_args': self.launch_args(),
            })
        return options

    def launch_args(self):
        """Return command-line settings needed for one-frame PT convergence."""
        if not self.path_tracing:
            return []
        denoiser = str(self.path_tracing_denoiser).lower()
        spp = self.path_tracing_spp
        return [
            '--/app/settings/persistent=false',
            '--/rtx/rendermode=PathTracing',
            '--/rtx-defaults/rendermode=PathTracing',
            '--/rtx/post/aa/op=0',
            '--/rtx-defaults/post/aa/op=0',
            '--/rtx/pathtracing/aa/op=2',
            '--/rtx-defaults/pathtracing/aa/op=2',
            '--/rtx/pathtracing/aa/filterRadius=1.0',
            '--/rtx-defaults/pathtracing/aa/filterRadius=1.0',
            f'--/rtx/pathtracing/spp={spp}',
            f'--/rtx/pathtracing/totalSpp={spp}',
            f'--/rtx/pathtracing/clampSpp={spp}',
            '--/rtx/pathtracing/maxBounces=4',
            '--/rtx/pathtracing/maxSpecularAndTransmissionBounces=6',
            '--/rtx/pathtracing/maxVolumeBounces=4',
            f'--/rtx/pathtracing/optixDenoiser/enabled={denoiser}',
            '--/rtx/pathtracing/optixDenoiser/temporalMode/enabled=false',
            '--/rtx/pathtracing/optixDenoiser/blendFactor=0.0',
            '--/rtx/pathtracing/adaptiveSampling/enabled=false',
            '--/rtx/resetPtAccumOnAnimTimeChange=true',
        ]

    def experience(self, environment=None):
        """Select zero-delay rendering so a boundary read sees the new frame."""
        if not self.path_tracing:
            return ''
        environment = os.environ if environment is None else environment
        if 'EXP_PATH' not in environment:
            raise ValueError('EXP_PATH is required for Path Tracing')
        return os.path.join(
            environment['EXP_PATH'], 'isaacsim.exp.base.zero_delay.kit')

    def apply(self, settings, replicator_settings, stage=None):
        """Apply the profile to live settings and optional USD stage metadata."""
        if self.path_tracing:
            replicator_settings.set_render_pathtraced(
                self.path_tracing_spp)
        else:
            replicator_settings.set_render_rtx_realtime('DLSS')

        for prefix in ('/rtx', '/rtx-defaults'):
            settings.set_string(f'{prefix}/rendermode', self.mode)
        if self.path_tracing:
            self._apply_path_tracing(settings)
        else:
            for prefix in ('/rtx', '/rtx-defaults'):
                settings.set_int(f'{prefix}/post/aa/op', 3)
        settings.set_bool('/rtx/post/motionblur/enabled', False)
        settings.set_bool('/omni/replicator/captureMotionBlur', False)

        if stage is not None:
            self._apply_stage_metadata(stage)
        self.verify(settings, stage)

    def _apply_path_tracing(self, settings):
        """Apply non-temporal PT settings for a complete sparse frame."""
        for prefix in ('/rtx', '/rtx-defaults'):
            settings.set_int(f'{prefix}/post/aa/op', 0)
            settings.set_int(f'{prefix}/pathtracing/aa/op', 2)
            settings.set_float(f'{prefix}/pathtracing/aa/filterRadius', 1.0)
            settings.set_int(
                f'{prefix}/pathtracing/spp', self.path_tracing_spp)
            settings.set_int(
                f'{prefix}/pathtracing/totalSpp', self.path_tracing_spp)
            settings.set_int(
                f'{prefix}/pathtracing/clampSpp', self.path_tracing_spp)
            settings.set_int(f'{prefix}/pathtracing/maxBounces', 4)
            settings.set_int(
                f'{prefix}/pathtracing/'
                'maxSpecularAndTransmissionBounces', 6)
            settings.set_int(f'{prefix}/pathtracing/maxVolumeBounces', 4)
            settings.set_bool(
                f'{prefix}/pathtracing/optixDenoiser/enabled',
                self.path_tracing_denoiser,
            )
            settings.set_bool(
                f'{prefix}/pathtracing/optixDenoiser/'
                'temporalMode/enabled', False)
            settings.set_float(
                f'{prefix}/pathtracing/optixDenoiser/blendFactor', 0.0)
            settings.set_bool(
                f'{prefix}/pathtracing/adaptiveSampling/enabled', False)
        settings.set_bool('/rtx/resetPtAccumOnAnimTimeChange', True)

    def _apply_stage_metadata(self, stage):
        """Author settings used when Hydra constructs camera render products."""
        layer_data = dict(stage.GetMetadata('customLayerData') or {})
        values = dict(layer_data.get('renderSettings') or {})
        values['rtx:rendermode'] = self.mode
        values['rtx:post:aa:op'] = 0 if self.path_tracing else 3
        if self.path_tracing:
            values.update({
                'rtx:pathtracing:aa:op': 2,
                'rtx:pathtracing:aa:filterRadius': 1.0,
                'rtx:pathtracing:spp': self.path_tracing_spp,
                'rtx:pathtracing:totalSpp': self.path_tracing_spp,
                'rtx:pathtracing:clampSpp': self.path_tracing_spp,
                'rtx:pathtracing:maxBounces': 4,
                'rtx:pathtracing:maxSpecularAndTransmissionBounces': 6,
                'rtx:pathtracing:maxVolumeBounces': 4,
                'rtx:pathtracing:optixDenoiser:enabled':
                self.path_tracing_denoiser,
                'rtx:pathtracing:optixDenoiser:temporalMode:enabled': False,
                'rtx:pathtracing:optixDenoiser:blendFactor': 0.0,
                'rtx:pathtracing:adaptiveSampling:enabled': False,
                'rtx:resetPtAccumOnAnimTimeChange': True,
            })
        layer_data['renderSettings'] = values
        stage.SetMetadata('customLayerData', layer_data)

    def verify(self, settings, stage=None):
        """Fail when stable, mode-critical renderer settings drift."""
        expected = {
            '/rtx/rendermode': self.mode,
            '/rtx-defaults/rendermode': self.mode,
        }
        if self.path_tracing:
            expected.update({
                '/rtx/pathtracing/spp': self.path_tracing_spp,
                '/rtx/pathtracing/totalSpp': self.path_tracing_spp,
                '/rtx/pathtracing/clampSpp': self.path_tracing_spp,
                '/rtx/pathtracing/optixDenoiser/enabled':
                self.path_tracing_denoiser,
                '/rtx/pathtracing/optixDenoiser/temporalMode/enabled': False,
                '/rtx/pathtracing/adaptiveSampling/enabled': False,
                '/rtx/resetPtAccumOnAnimTimeChange': True,
            })
        else:
            expected.update({
                '/rtx/post/aa/op': 3,
                '/rtx-defaults/post/aa/op': 3,
            })
        mismatches = [
            path for path, value in expected.items()
            if settings.get(path) != value
        ]
        if stage is not None:
            layer_data = stage.GetMetadata('customLayerData') or {}
            values = layer_data.get('renderSettings') or {}
            if values.get('rtx:rendermode') != self.mode:
                mismatches.append('stage renderer')
            if self.path_tracing and (
                    values.get('rtx:pathtracing:spp')
                    != self.path_tracing_spp):
                mismatches.append('stage Path Tracing SPP')
        if mismatches:
            raise RuntimeError(
                'Renderer setting drift: ' + ', '.join(mismatches))
