# Copyright 2023-2026 Huawei Technologies Co., Ltd
#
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
""" test amp """
import mindspore as ms
from mindspore.train import amp
from mindspore import nn, ops
import numpy as np

class NetWithBranch(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 6, 2, pad_mode='valid')
        self.relu = ops.ReLU()
        self.bn = nn.BatchNorm2d(6)

    def construct(self, x):
        x = self.conv(x)
        y1 = self.relu(x)
        y2 = self.bn(x)
        x = y1 + y2
        return x


def test_net_with_branch():
    """
    Feature: Test amp o1.
    Description: Input x has two branch, one need cast, the other don't need to.
    Expectation: Success.
    """
    network = NetWithBranch()
    x = ms.Tensor(np.ones([1, 1, 4, 4]), ms.float32)
    y = network(x)
    # enable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = True # pylint:disable=protected-access
    stree = ms.rewrite.SymbolTree.create(network)
    amp._insert_cast_for_operators(stree, ms.float16, False, white_list=amp.AMP_WHITE_LIST) # pylint:disable=protected-access
    amp._remove_duplicated_cast(stree, ms.float16) # pylint:disable=protected-access
    codes = stree.get_code()
    assert codes.count("x = amp_cast(x, mindspore.float16)") == 1, codes
    assert codes.count("weight_var = amp_cast(self.weight, mindspore.float16)") == 1, codes
    assert codes.count("output = self.conv2d(x, weight_var)") == 1, codes
    assert codes.count("output = amp_cast(output, mindspore.float32)") == 2, codes
    assert codes.count("output_var = amp_cast(output, mindspore.float16)") == 1, codes
    assert codes.count("bias_var = amp_cast(self.bias, mindspore.float16)") == 1, codes
    assert codes.count("output = self.bias_add(output_var, bias_var)") == 1, codes
    assert codes.count("x_var = amp_cast(x, mindspore.float16)") == 1, codes
    assert codes.count("y1 = self.relu(x_var)") == 1, codes
    assert codes.count("y1 = amp_cast(y1, mindspore.float32)") == 1, codes
    new_net = stree.get_network()
    # disable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = False # pylint:disable=protected-access
    y1 = new_net(x)
    assert np.allclose(y.asnumpy(), y1.asnumpy(), 0.001, 0.001)


class NetWithIf(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.conv2 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.conv3 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.conv4 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.conv5 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.relu = ops.ReLU()
        self.bn = nn.BatchNorm2d(1)

    def construct(self, x):
        x = self.conv1(x)
        if self.relu(x) is not None:
            x = self.conv2(x)
            x = self.bn(x)
        else:
            x = self.conv3(x)
            x = self.conv4(x)
        x = self.conv5(x)
        return x


def test_net_with_if():
    """
    Feature: Test amp o1.
    Description: Network has if statement, check whether casts are inserted correctly.
    Expectation: Success.
    """
    network = NetWithIf()
    x = ms.Tensor(np.ones([1, 1, 4, 4]), ms.float32)
    y = network(x)
    # enable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = True # pylint:disable=protected-access
    stree = ms.rewrite.SymbolTree.create(network)
    amp._insert_cast_for_operators(stree, ms.float16, False, white_list=amp.AMP_WHITE_LIST) # pylint:disable=protected-access
    amp._remove_duplicated_cast(stree, ms.float16) # pylint:disable=protected-access
    codes = stree.get_code()
    assert codes.count("x = amp_cast(x, mindspore.float16)") == 5, codes
    assert codes.count("weight_var = amp_cast(self.weight, mindspore.float16)") == 5, codes
    assert codes.count("output = self.conv2d(x, weight_var)") == 5, codes
    assert codes.count("output = amp_cast(output, mindspore.float32)") == 10, codes
    assert codes.count("output_var = amp_cast(output, mindspore.float16)") == 5, codes
    assert codes.count("bias_var = amp_cast(self.bias, mindspore.float16)") == 5, codes
    assert codes.count("output = self.bias_add(output_var, bias_var)") == 5, codes
    assert codes.count("x_var = amp_cast(x, mindspore.float16)") == 1, codes
    assert codes.count("relu_var = self.relu(x_var)") == 1, codes
    assert codes.count("relu_var = amp_cast(relu_var, mindspore.float32)") == 1, codes
    new_net = stree.get_network()
    # disable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = False # pylint:disable=protected-access
    y1 = new_net(x)
    assert np.allclose(y.asnumpy(), y1.asnumpy(), 0.001, 0.001)


class NetWithClassFunction(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.conv2 = nn.Conv2d(1, 1, 2, pad_mode='valid')
        self.relu = ops.ReLU()
        self.bn = nn.BatchNorm2d(1)

    def construct(self, x):
        x = self.conv1(x)
        x = self.inner_function(x)
        return x

    def inner_function(self, x):
        x = self.conv2(x)
        x = self.relu(x)
        x = self.bn(x)
        return x


def test_net_with_class_function():
    """
    Feature: Test amp o1.
    Description: Network has class function, check whether casts are inserted correctly.
    Expectation: Success.
    """
    ms.set_context(mode=ms.GRAPH_MODE, save_graphs=True, save_graphs_path="./graphs")
    network = NetWithClassFunction()
    x = ms.Tensor(np.ones([1, 1, 4, 4]), ms.float32)
    y = network(x)
    # enable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = True # pylint:disable=protected-access
    stree = ms.rewrite.SymbolTree.create(network)
    amp._insert_cast_for_operators(stree, ms.float16, False, white_list=amp.AMP_WHITE_LIST) # pylint:disable=protected-access
    amp._remove_duplicated_cast(stree, ms.float16) # pylint:disable=protected-access
    codes = stree.get_code()
    assert codes.count("x = amp_cast(x, mindspore.float16)") == 3, codes
    assert codes.count("weight_var = amp_cast(self.weight, mindspore.float16)") == 2, codes
    assert codes.count("output = self.conv2d(x, weight_var)") == 2, codes
    assert codes.count("output = amp_cast(output, mindspore.float32)") == 4, codes
    assert codes.count("output_var = amp_cast(output, mindspore.float16)") == 2, codes
    assert codes.count("bias_var = amp_cast(self.bias, mindspore.float16)") == 2, codes
    assert codes.count("output = self.bias_add(output_var, bias_var)") == 2, codes
    assert codes.count("x = self.relu(x)") == 1, codes
    assert codes.count("x = amp_cast(x, mindspore.float32)") == 1, codes
    new_net = stree.get_network()
    # disable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = False # pylint:disable=protected-access
    y1 = new_net(x)
    assert np.allclose(y.asnumpy(), y1.asnumpy(), 0.001, 0.001)

class CellAndOps(nn.Cell):
    def __init__(self):
        super().__init__()
        self.relu = nn.Dense(1, 1)
        self.abs = ops.Abs()

    def construct(self, x):
        x = self.relu(x)
        x = self.abs(x)
        return x

def test_cell_and_ops():
    """
    Feature: Test amp o1.
    Description: Network with cells and ops.
    Expectation: Success.
    """
    network = CellAndOps()
    # enable parse mindspore cells
    ms.rewrite.common.namespace._ms_cells_to_subtree = True # pylint:disable=protected-access
    stree = ms.rewrite.SymbolTree.create(network)
    amp._insert_cast_for_operators(stree, ms.float16, False, white_list=amp.AMP_WHITE_LIST) # pylint:disable=protected-access
    amp._remove_duplicated_cast(stree, ms.float16) # pylint:disable=protected-access
    codes = stree.get_code()
    # amp_cast should not exist in `class CellAndOpsOpt(CellAndOps, nn.Cell)`
    assert codes.count("x = amp_cast(x, mindspore.float16)") == 0, codes
    assert codes.count("x = amp_cast(x, mindspore.float32)") == 4, codes

def _amp_local_dense_net():
    """Build a Cell whose class is defined in function scope."""
    class LocalNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.fc = nn.Dense(2, 2)

        def construct(self, x):
            return self.fc(x)

    return LocalNet()


def _amp_nested_local_dense_net():
    """Build a Cell that nests another locally defined Cell."""
    class LocalSub(nn.Cell):
        def __init__(self):
            super().__init__()
            self.fc = nn.Dense(2, 2)

        def construct(self, x):
            return self.fc(x)

    class LocalNet(nn.Cell):
        def __init__(self):
            super().__init__()
            self.sub = LocalSub()

        def construct(self, x):
            return self.sub(x)

    return LocalNet()


class _TopLevelAmpDenseNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.fc = nn.Dense(2, 2)

    def construct(self, x):
        return self.fc(x)


class ShadowedAmpNet(nn.Cell):
    """Module-level Cell. A function-local class of the same name must not inherit this."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Dense(2, 2)

    def construct(self, x):
        return self.fc(x) + 1.0


def _amp_shadowed_local_net():
    """Build a Cell whose name shadows the module-level ShadowedAmpNet."""
    class ShadowedAmpNet(nn.Cell):  # pylint: disable=redefined-outer-name
        def __init__(self):
            super().__init__()
            self.fc = nn.Dense(2, 2)

        def construct(self, x):
            return self.fc(x)

    return ShadowedAmpNet()


def _amp_forward(net, amp_level, x):
    wrapped = amp.auto_mixed_precision(net, amp_level=amp_level)
    return wrapped(x)


def _copy_parameters(src, dst):
    """Copy parameter values so later AMP casts do not alias src and dst."""
    src_params = list(src.get_parameters())
    dst_params = list(dst.get_parameters())
    assert len(src_params) == len(dst_params)
    for p_src, p_dst in zip(src_params, dst_params):
        p_dst.set_data(ms.Tensor(p_src.asnumpy(), p_src.dtype))


def _run_in_pynative(test_fn):
    """Run test_fn in PyNative mode and restore the previous mode.

    device_target is left unchanged so the case follows the current backend.
    """
    saved_mode = ms.get_context("mode")
    ms.set_context(mode=ms.PYNATIVE_MODE)
    try:
        test_fn()
    finally:
        ms.set_context(mode=saved_mode)


def _assert_local_matches_top(make_local, make_top, x):
    """O0/O1/O2 outputs of a local Cell and a same-weight top-level Cell should match."""
    ref = make_local()
    for level in ("O0", "O1", "O2"):
        # Recreate nets so a level does not reuse a network already processed by AMP.
        local = make_local()
        top = make_top()
        _copy_parameters(ref, local)
        _copy_parameters(ref, top)
        local_y = _amp_forward(local, level, x)
        top_y = _amp_forward(top, level, x)
        assert local_y.shape == (2, 2), "local amp_level=%s got shape %s" % (level, local_y.shape)
        assert top_y.shape == (2, 2), "top-level amp_level=%s got shape %s" % (level, top_y.shape)
        assert np.allclose(local_y.asnumpy(), top_y.asnumpy(), 0.001, 0.001), \
            "amp_level=%s local and top-level outputs differ" % level


def test_auto_mixed_precision_o1_local_cell_no_name_error():
    """
    Feature: auto_mixed_precision O1 with a Cell defined in function scope.
    Description: O1 rewrite used to raise NameError because the generated class
                 inherits the original local class that is not importable.
    Expectation: O0, O1 and O2 all run, and each level matches a top-level Cell
                 with the same weights.
    """
    def _case():
        x = ms.Tensor(np.ones([2, 2]), ms.float32)
        _assert_local_matches_top(_amp_local_dense_net, _TopLevelAmpDenseNet, x)

    _run_in_pynative(_case)


def test_auto_mixed_precision_o1_nested_local_cell_no_name_error():
    """
    Feature: auto_mixed_precision O1 with nested locally defined Cells.
    Description: Both the top Cell and a sub Cell are defined in function scope.
                 The forward is one Dense, so it is compared with a top-level Dense
                 that has the same weights.
    Expectation: O0, O1 and O2 all run, and each level matches that top-level Cell.
    """
    def _case():
        x = ms.Tensor(np.ones([2, 2]), ms.float32)
        _assert_local_matches_top(_amp_nested_local_dense_net, _TopLevelAmpDenseNet, x)

    _run_in_pynative(_case)


def test_auto_mixed_precision_local_and_toplevel_cell():
    """
    Feature: auto_mixed_precision on local Cell and module-level Cell.
    Description: Compare O0/O1/O2 for a locally defined Cell and a top-level Cell
                 with the same structure and the same weights.
    Expectation: All levels succeed and the outputs match within tolerance.
    """
    def _case():
        x = ms.Tensor(np.ones([2, 2]), ms.float32)
        _assert_local_matches_top(_amp_local_dense_net, _TopLevelAmpDenseNet, x)

    _run_in_pynative(_case)


def test_auto_mixed_precision_o1_shadowed_local_class_keeps_origin_base():
    """
    Feature: auto_mixed_precision O1 when a local Cell shadows a module attribute.
    Description: The local class and the module attribute share a name but are not
                 the same object. Importing the attribute would overwrite the class
                 injected for the rewritten base.
    Expectation: O1 subclasses the local class, and its output matches a top-level
                 Dense with the same weights.
    """
    def _case():
        local = _amp_shadowed_local_net()
        origin_cls = type(local)
        assert origin_cls is not ShadowedAmpNet
        assert origin_cls.__name__ == ShadowedAmpNet.__name__
        top = _TopLevelAmpDenseNet()
        _copy_parameters(local, top)
        wrapped = amp.auto_mixed_precision(local, amp_level="O1")
        assert origin_cls in type(wrapped).__mro__
        assert ShadowedAmpNet not in type(wrapped).__mro__
        x = ms.Tensor(np.ones([2, 2]), ms.float32)
        local_y = wrapped(x)
        top_y = _amp_forward(top, "O1", x)
        assert local_y.shape == (2, 2), "local got shape %s" % (local_y.shape,)
        assert np.allclose(local_y.asnumpy(), top_y.asnumpy(), 0.001, 0.001)

    _run_in_pynative(_case)
