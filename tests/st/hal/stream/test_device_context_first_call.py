# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""First asynchronous operator and runtime synchronization share one device context."""
import subprocess
import sys
import textwrap

import pytest

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
          card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('operator', ['add', 'sin'])
def test_first_operator_then_synchronize(operator):
    """
    Feature: Concurrent first access to the Ascend device context.
    Description: Synchronize immediately after an asynchronous first operator in a fresh process.
    Expectation: No duplicate context, crash or invalid device type; output remains correct.
    """
    program = textwrap.dedent('''
        import sys
        import numpy as np
        import mindspore as ms

        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        values = np.ones((2, 3), np.float32)
        x = ms.Tensor(values)
        if sys.argv[1] == "add":
            result = ms.mint.add(x, x)
            expected = values + values
        else:
            result = ms.mint.sin(x)
            expected = np.sin(values)
        ms.runtime.synchronize()
        np.testing.assert_allclose(result.asnumpy(), expected, rtol=1e-5, atol=1e-6)
    ''')
    # Each process must exercise initialization, not an already populated cache.
    for iteration in range(8):
        result = subprocess.run([sys.executable, '-c', program, operator], check=False,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, (
            f'{operator}, fresh process {iteration}: {result.stdout}\n{result.stderr}')
