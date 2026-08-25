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
"""Unit tests for renderer configuration without importing Isaac Sim."""

import unittest

from rendering import RendererConfig, should_render_action, \
    validate_render_interval


class RendererConfigTest(unittest.TestCase):
    """Validate renderer environment parsing and startup options."""

    def test_default_profile_preserves_realtime_dlss(self):
        config = RendererConfig.from_env({})

        self.assertFalse(config.path_tracing)
        self.assertEqual(config.mode, 'RaytracedLighting')
        self.assertEqual(config.simulation_app_options(True), {
            'headless': True,
            'renderer': 'RaytracedLighting',
            'anti_aliasing': 3,
        })
        self.assertEqual(config.experience({}), '')

    def test_path_tracing_profile_uses_one_frame_total_spp(self):
        config = RendererConfig.from_env({
            'FLUXBISIM_RENDERER': 'pt',
            'FLUXBISIM_PT_SPP': '8',
            'FLUXBISIM_PT_DENOISER': 'false',
            'FLUXBISIM_PT_WARMUP_FRAMES': '2',
        })

        self.assertTrue(config.path_tracing)
        self.assertEqual(config.path_tracing_spp, 8)
        self.assertFalse(config.path_tracing_denoiser)
        self.assertEqual(config.path_tracing_warmup_frames, 2)
        self.assertIn('--/rtx/pathtracing/spp=8', config.launch_args())
        self.assertIn('--/rtx/pathtracing/totalSpp=8', config.launch_args())
        self.assertEqual(
            config.experience({'EXP_PATH': '/isaac/apps'}),
            '/isaac/apps/isaacsim.exp.base.zero_delay.kit',
        )

    def test_path_tracing_verification_ignores_post_aa_rewrites(self):
        config = RendererConfig.from_env({
            'FLUXBISIM_RENDERER': 'pathtracing',
            'FLUXBISIM_PT_SPP': '4',
        })
        settings = {
            '/rtx/rendermode': 'PathTracing',
            '/rtx-defaults/rendermode': 'PathTracing',
            '/rtx/pathtracing/spp': 4,
            '/rtx/pathtracing/totalSpp': 4,
            '/rtx/pathtracing/clampSpp': 4,
            '/rtx/pathtracing/optixDenoiser/enabled': True,
            '/rtx/pathtracing/optixDenoiser/temporalMode/enabled': False,
            '/rtx/pathtracing/adaptiveSampling/enabled': False,
            '/rtx/resetPtAccumOnAnimTimeChange': True,
            # Isaac/Hydra may rewrite post AA after camera startup; it does
            # not control the Path Tracing sampler.
            '/rtx/post/aa/op': 3,
        }

        config.verify(settings)

    def test_invalid_environment_values_fail_early(self):
        with self.assertRaisesRegex(ValueError, 'FLUXBISIM_RENDERER'):
            RendererConfig.from_env({'FLUXBISIM_RENDERER': 'unknown'})
        with self.assertRaisesRegex(ValueError, 'FLUXBISIM_PT_SPP'):
            RendererConfig.from_env({'FLUXBISIM_PT_SPP': '0'})
        with self.assertRaisesRegex(ValueError, 'FLUXBISIM_PT_DENOISER'):
            RendererConfig.from_env({'FLUXBISIM_PT_DENOISER': 'maybe'})

    def test_render_interval_marks_chunk_boundaries(self):
        rendered = [
            index for index in range(32)
            if should_render_action(index, 8)
        ]

        self.assertEqual(rendered, [7, 15, 23, 31])

    def test_sparse_rendering_rejects_unsafe_modes(self):
        validate_render_interval(32, 32, True, False, True, False)
        with self.assertRaisesRegex(ValueError, 'divide'):
            validate_render_interval(32, 5, True, False, True, False)
        with self.assertRaisesRegex(ValueError, 'Path Tracing'):
            validate_render_interval(32, 32, False, False, True, False)
        with self.assertRaisesRegex(ValueError, 'Path Tracing'):
            validate_render_interval(32, 32, True, True, True, False)


if __name__ == '__main__':
    unittest.main()
