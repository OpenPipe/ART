from enum import Enum
import sys
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from art.megatron.prefix_tree_packing import prefix_tree_pack
import art.megatron.routed_experts as routed_experts_mod
from art.megatron.routed_experts import (
    CURRENT_ROUTES,
    RoutingContext,
    _routing,
    capture_routes,
    prepare_routes,
    set_routing_layout,
    use_routes,
    validate_routes,
)
from art.trainer_rank import ForwardInput, ForwardOutput, TrainerRank
from art.trainer_rank._impl import _ForwardItem, _MemoryCheck


def router(topk=1, layers=1, num_moe_experts=4):
    return SimpleNamespace(
        topk=topk,
        config=SimpleNamespace(
            num_moe_experts=num_moe_experts,
            num_layers=layers,
            sequence_parallel=False,
        ),
        router_replay=SimpleNamespace(target_topk_idx=None, router_replay_action=None),
    )


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(3, 1, 2),
        torch.full((3, 1, 2), -1),
        torch.zeros(2, 1, 2, dtype=torch.long),
        torch.tensor([[[0, 4]]] * 3),
        torch.tensor([[[1, 1]]] * 3),
    ],
)
def test_replay_rejects_missing_misaligned_and_invalid_experts(bad):
    with pytest.raises(ValueError):
        validate_routes(bad, 3, 1, [(router(topk=2), 0)])


def test_replay_uses_all_model_layers_and_owns_input_snapshot():
    routes = torch.tensor([[[0, 0], [1, 2]], [[0, 0], [2, 3]]])
    owned = validate_routes(routes, 2, 2, [(router(topk=2), 1)])
    routes.fill_(-1)
    assert owned[:, 1].tolist() == [[1, 2], [2, 3]]


@pytest.mark.parametrize("compact", [False, True])
def test_sharded_replay_uses_global_moe_frequency_and_negative_indices(compact):
    # This rank owns the last two of three global MoE layers.
    bindings = [(router(layers=6), layer) for layer in (3, -1)]
    for binding, _ in bindings:
        binding.config.moe_layer_freq = [0, 1, 0, 1, 0, 1]
    routes = torch.tensor([[[0], [1], [0], [2], [0], [3]]])
    if compact:
        routes = routes[:, 1::2]
    owned = validate_routes(routes, 1, 6, bindings)
    ctx = prepare_routes(
        [SimpleNamespace(routed_experts=owned)],
        prefix_tree_pack([torch.tensor([1])], max_depth=2),
        SimpleNamespace(token_uids=None, attention_state=None),
        bindings,
        "cpu",
    )
    assert ctx is not None and ctx.visit_targets is None
    assert [ctx.targets[id(r)]["attention"].item() for r, _ in bindings] == [2, 3]


def test_forward_routes_align_with_inputs_without_shift_and_group_separately():
    rank = TrainerRank.__new__(TrainerRank)
    rank.runtime = SimpleNamespace(provider=SimpleNamespace(num_layers=1))
    rank._routing_bindings = [(router(), 0)]
    rank._ensure_checkpoint_slots_for = lambda *_args, **_kwargs: None
    rank._resolve_slot_ref = lambda *_args, **_kwargs: None
    tokens = torch.tensor([1, 2, 3])
    routes = torch.tensor([[[0]], [[1]], [[2]]])
    replay = ForwardInput(
        input_tokens=tokens, routed_experts=routes, hidden_states=True
    )
    normal = ForwardInput(input_tokens=tokens, hidden_states=True)
    item = rank._forward_item(replay)
    assert torch.equal(item.routed_experts, routes)
    groups = rank._group_active_request_indices([replay, normal, replay])
    assert [indices for _key, indices in groups] == [(0, 2), (1,)]


def test_group_compact_and_full_routes_separately():
    rank = TrainerRank.__new__(TrainerRank)
    rank._resolve_slot_ref = lambda *_args, **_kwargs: None
    requests = [
        ForwardInput(
            input_tokens=torch.arange(length),
            routed_experts=torch.zeros(length, width, 1, dtype=torch.long),
            hidden_states=True,
        )
        for length, width in [(2, 23), (2, 52), (3, 23)]
    ]
    groups = rank._group_active_request_indices(requests, ensure_slots=False)
    assert [indices for _, indices in groups] == [(0, 2), (1,)]


@pytest.mark.parametrize("items", [[], [SimpleNamespace(routed_experts=None)]])
def test_prepare_routes_skips_unrouted_waves(items):
    assert prepare_routes(items, None, None, (), "cpu") is None


@pytest.mark.parametrize("width, expected", [(4, 3), (2, 1)])
def test_prepare_routes_infers_full_and_compact_layers_for_fused_waves(width, expected):
    binding = router(layers=4)
    binding.config.moe_layer_freq = [0, 1, 0, 1]
    tokens = torch.tensor([1, 2])
    item = SimpleNamespace(
        routed_experts=torch.arange(width).view(1, width, 1).expand(2, width, 1)
    )
    prepared = SimpleNamespace(token_uids=torch.tensor([[0, 1]]), attention_state=None)
    # Stark's fused-wave engine only has the local router on this pipeline stage.
    context = prepare_routes(
        [item], prefix_tree_pack([tokens], max_depth=2), prepared, [(binding, 3)], "cpu"
    )
    assert context is not None
    assert context.targets[id(binding)]["attention"].tolist() == [
        [expected],
        [expected],
    ]


@pytest.mark.parametrize("explicit", [True, False])
def test_looped_replay_indexes_logical_visits_on_a_partial_pipeline_stage(explicit):
    rank = TrainerRank.__new__(TrainerRank)
    rank.runtime = SimpleNamespace(
        provider=SimpleNamespace(num_layers=4, art_num_route_layers=6)
    )
    binding = router(layers=4, num_moe_experts=8)
    binding.config.moe_layer_freq = [1] * 4
    if not explicit:
        # Stark calls prepare_routes with five arguments. Only the router
        # config exposes the global visit count on this partial stage.
        binding.config.art_num_route_layers = 6
    binding._art_route_visit_indices = (2, 4)
    rank._routing_bindings = [(binding, 2)]
    tokens = torch.tensor([1, 2])
    item = rank._forward_item(
        ForwardInput(
            input_tokens=tokens,
            routed_experts=torch.arange(6).view(1, 6, 1).expand(2, 6, 1),
            hidden_states=True,
        )
    )
    prepared = SimpleNamespace(token_uids=torch.tensor([[0, 1]]), attention_state=None)
    context = prepare_routes(
        [item],
        prefix_tree_pack([tokens], max_depth=2),
        prepared,
        rank._routing_bindings,
        "cpu",
        **({"total_layers": rank._num_route_layers()} if explicit else {}),
    )
    assert context is not None and context.visit_targets is not None
    visits = context.visit_targets[id(binding)]
    assert visits[2]["attention"].tolist() == [[2], [2]]
    assert visits[4]["attention"].tolist() == [[4], [4]]


def test_prefix_routes_use_reference_sequence_and_cp_padding_is_explicit():
    tokens = [torch.tensor([1, 2, 3]), torch.tensor([1, 2, 4])]
    routes = [torch.tensor([[[0]], [[1]], [[2]]]), torch.tensor([[[2]], [[3]], [[3]]])]
    items = [
        _ForwardItem(ForwardInput(input_tokens=t), t, None, r)
        for t, r in zip(tokens, routes)
    ]
    packed = prefix_tree_pack(tokens, max_depth=2)
    binding = router()
    prepared = SimpleNamespace(
        token_uids=torch.tensor([[2, 0, -1, 3, 1]]),
        attention_state=SimpleNamespace(
            gdn_execution_plan=SimpleNamespace(gdn_token_indices=[3, 0, 1])
        ),
    )
    context = prepare_routes(
        items, packed, prepared, [(binding, 0)], "cpu", total_layers=1
    )
    assert context is not None
    assert context.targets[id(binding)]["attention"].flatten().tolist() == [
        2,
        0,
        0,
        3,
        1,
    ]
    assert context.targets[id(binding)]["gdn"].flatten().tolist() == [3, 0, 1]


@pytest.mark.parametrize("reentrant", [False, True])
def test_two_live_graphs_recompute_their_own_routes_and_layout(monkeypatch, reentrant):
    class Action(Enum):
        REPLAY_FORWARD = 1

    monkeypatch.setitem(
        sys.modules,
        "megatron.core.transformer.moe.router_replay",
        SimpleNamespace(RouterReplayAction=Action),
    )
    binding = router()

    def route(logits):
        replay = binding.router_replay
        assert replay.router_replay_action is Action.REPLAY_FORWARD
        return logits.softmax(-1).gather(1, replay.target_topk_idx).square().sum()

    binding._art_rank_original_routing = route
    values = torch.tensor([[0.3, 0.7, 0.1, 0.2]], requires_grad=True)
    outputs = []
    for expert in (0, 2):
        context = RoutingContext(
            {
                id(binding): {
                    "attention": torch.tensor([[1]]),
                    "gdn": torch.tensor([[expert]]),
                }
            }
        )
        with use_routes(context):
            set_routing_layout("gdn")
            function = capture_routes(lambda x: _routing(binding, x))
            # Later layout changes must not alter the captured checkpoint.
            set_routing_layout("attention")
            outputs.append(checkpoint(function, values, use_reentrant=reentrant))
    assert CURRENT_ROUTES.get() is None
    assert binding.router_replay.target_topk_idx is None
    sum(outputs).backward()
    expected = values.detach().clone().requires_grad_()
    expected.softmax(-1)[:, [0, 2]].square().sum().backward()
    torch.testing.assert_close(values.grad, expected.grad)
    assert binding.router_replay.target_topk_idx is None
    assert binding.router_replay.router_replay_action is None


def test_routed_single_target_uses_packed_pricing_and_short_request_guard():
    from art.trainer_rank import _impl

    long_tokens = torch.arange(128)
    long_routes = torch.zeros((128, 1, 1), dtype=torch.long)
    long_req = ForwardInput(
        input_tokens=long_tokens,
        target_tokens=long_tokens,
        routed_experts=long_routes,
    )
    short_tokens = torch.arange(16)
    short_routes = torch.zeros((16, 1, 1), dtype=torch.long)
    short_req = ForwardInput(
        input_tokens=short_tokens,
        target_tokens=short_tokens,
        routed_experts=short_routes,
    )
    hidden_routes_req = ForwardInput(
        input_tokens=long_tokens,
        target_tokens=long_tokens,
        routed_experts=long_routes,
        hidden_states=True,
    )

    assert _impl._request_mix_key(long_req) == "target:single+routes"
    assert not _impl._short_request(long_req)
    assert _impl._short_request(short_req)

    sig_routes = _impl._MemorySignature(
        topology=(1, 1, 4, 1),
        planner_coefficients=(2, "gdn-moe-h2048-h200-bf16"),
        slot_group_count=1,
        request_mix=("target:single+routes",),
        grad_enabled=True,
        grad_modes=(True,),
        short_requests=False,
    )
    sig_routes_short = _impl._MemorySignature(
        topology=(1, 1, 4, 1),
        planner_coefficients=(2, "gdn-moe-h2048-h200-bf16"),
        slot_group_count=1,
        request_mix=("target:single+routes",),
        grad_enabled=True,
        grad_modes=(True,),
        short_requests=True,
    )
    sig_routes_hidden = _impl._MemorySignature(
        topology=(1, 1, 4, 1),
        planner_coefficients=(2, "gdn-moe-h2048-h200-bf16"),
        slot_group_count=1,
        request_mix=(_impl._request_mix_key(hidden_routes_req),),
        grad_enabled=True,
        grad_modes=(True,),
        short_requests=False,
    )
    sig_routes_nograd = _impl._MemorySignature(
        topology=(1, 1, 4, 1),
        planner_coefficients=(2, "gdn-moe-h2048-h200-bf16"),
        slot_group_count=1,
        request_mix=("target:single+routes",),
        grad_enabled=False,
        grad_modes=(False,),
        short_requests=False,
    )

    assert _impl._packed_priced(sig_routes, one_layer_recompute=True)
    assert not _impl._packed_priced(sig_routes, one_layer_recompute=False)
    assert not _impl._packed_priced(sig_routes_short, one_layer_recompute=True)
    assert not _impl._packed_priced(sig_routes_hidden, one_layer_recompute=True)
    assert not _impl._packed_priced(sig_routes_nograd, one_layer_recompute=True)


def test_validate_routes_preserves_compact_dtypes_and_owns_snapshot():
    # uint8 with 256 experts (including max expert ID 255) — both sorted and unsorted.
    u8_unsorted = torch.tensor(
        [
            [[255, 0, 128, 7, 64, 3, 200, 15], [9, 1, 254, 12, 33, 44, 55, 66]],
            [[10, 2, 255, 99, 11, 22, 33, 44], [255, 254, 253, 252, 0, 1, 2, 3]],
        ],
        dtype=torch.uint8,
    )
    u8_sorted = u8_unsorted.sort(dim=-1).values
    bindings_256 = [
        (router(topk=8, layers=2, num_moe_experts=256), 0),
        (router(topk=8, layers=2, num_moe_experts=256), 1),
    ]
    for src in (u8_unsorted, u8_sorted):
        expected = src.tolist()
        buf = src.clone()
        owned = validate_routes(buf, 2, 2, bindings_256)
        assert owned.dtype == torch.uint8
        assert owned.is_contiguous()
        assert owned.device.type == "cpu"
        assert owned.data_ptr() != buf.data_ptr()
        buf.fill_(0)
        assert owned.tolist() == expected

    # uint8 with < 256 experts (128).
    u8_128 = torch.tensor([[[127, 0]], [[64, 127]]], dtype=torch.uint8)
    owned_128 = validate_routes(
        u8_128, 2, 1, [(router(topk=2, layers=1, num_moe_experts=128), 0)]
    )
    assert owned_128.dtype == torch.uint8
    u8_128.fill_(0)
    assert owned_128.tolist() == [[[127, 0]], [[64, 127]]]

    # uint16 for 257..65535 experts, including IDs > 32767 (int16 max).
    u16 = torch.tensor(
        [
            [[65534, 40000, 32768, 257, 100, 0]],
            [[1, 500, 32767, 32768, 50000, 65534]],
        ],
        dtype=torch.uint16,
    )
    expected_u16 = u16.tolist()
    owned_u16 = validate_routes(
        u16, 2, 1, [(router(topk=6, layers=1, num_moe_experts=65535), 0)]
    )
    assert owned_u16.dtype == torch.uint16
    assert owned_u16.is_contiguous()
    assert owned_u16.data_ptr() != u16.data_ptr()
    u16.fill_(0)
    assert owned_u16.tolist() == expected_u16

    # Non-contiguous transposed & sliced views produce compact owned snapshots.
    big = torch.tensor(
        [
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
            [[8, 9], [10, 11]],
            [[12, 13], [14, 15]],
        ],
        dtype=torch.uint8,
    )
    view = big[:2].transpose(0, 1)
    assert not view.is_contiguous()
    expected_view = view.tolist()
    owned_view = validate_routes(
        view,
        2,
        2,
        [
            (router(topk=2, layers=2, num_moe_experts=16), 0),
            (router(topk=2, layers=2, num_moe_experts=16), 1),
        ],
    )
    assert owned_view.dtype == torch.uint8
    assert owned_view.is_contiguous()
    assert owned_view.untyped_storage().nbytes() == owned_view.numel()
    big.fill_(0)
    assert owned_view.tolist() == expected_view

    # Empty token dimension succeeds without crashing.
    empty = torch.empty((0, 2, 2), dtype=torch.uint8)
    owned_empty = validate_routes(
        empty, 0, 2, [(router(topk=2, layers=2, num_moe_experts=256), 0)]
    )
    assert owned_empty.dtype == torch.uint8
    assert owned_empty.shape == (0, 2, 2)


def test_validate_routes_rejects_invalid_compact_and_heterogeneous_inputs():
    bindings_u8_128 = [(router(topk=4, layers=1, num_moe_experts=128), 0)]
    bindings_u16_512 = [(router(topk=4, layers=1, num_moe_experts=512), 0)]
    bindings_u16_65535 = [(router(topk=2, layers=1, num_moe_experts=65535), 0)]

    # Non-integer dtypes.
    for bad_dtype in (torch.bool, torch.float32, torch.complex64):
        with pytest.raises(ValueError, match="integer expert IDs"):
            validate_routes(torch.zeros((2, 1, 2), dtype=bad_dtype), 2, 1, [])

    # Wrong rank / shape.
    for bad_shape in (
        torch.zeros((2, 2), dtype=torch.uint8),
        torch.zeros((2, 1, 2, 1), dtype=torch.uint8),
        torch.zeros((3, 1, 2), dtype=torch.uint8),
        torch.zeros((2, 2, 2), dtype=torch.uint8),
    ):
        with pytest.raises(ValueError, match="shape"):
            validate_routes(bad_shape, 2, 1, [])

    # Wrong topk (including empty token count).
    with pytest.raises(ValueError, match="expert count/top-k"):
        validate_routes(
            torch.empty((0, 1, 3), dtype=torch.uint8), 0, 1, bindings_u8_128
        )

    # Negative expert IDs in signed integer dtypes, including in unbound layers.
    for signed_dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        neg_unbound = torch.tensor([[[-1, 0], [1, 2]]], dtype=signed_dtype)
        with pytest.raises(ValueError, match="negative"):
            validate_routes(
                neg_unbound, 1, 2, [(router(topk=2, layers=2, num_moe_experts=4), 1)]
            )

    # Out-of-bounds expert IDs in compact uint8 & uint16.
    with pytest.raises(ValueError, match="expert count/top-k"):
        validate_routes(
            torch.tensor([[[0, 1, 2, 128]]], dtype=torch.uint8), 1, 1, bindings_u8_128
        )
    with pytest.raises(ValueError, match="expert count/top-k"):
        validate_routes(
            torch.tensor([[[0, 1, 2, 512]]], dtype=torch.uint16), 1, 1, bindings_u16_512
        )
    with pytest.raises(ValueError, match="expert count/top-k"):
        validate_routes(
            torch.tensor([[[0, 1, 2, 40000]]], dtype=torch.uint16),
            1,
            1,
            bindings_u16_512,
        )
    with pytest.raises(ValueError, match="expert count/top-k"):
        validate_routes(
            torch.tensor([[[0, 65535]]], dtype=torch.uint16), 1, 1, bindings_u16_65535
        )

    # Duplicates in uint8 & uint16: topk=2, unsorted topk=4, row > 0 after
    # strictly-increasing row 0, and high uint16 values (> 32767).
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(
            torch.tensor([[[5, 5]]], dtype=torch.uint8),
            1,
            1,
            [(router(topk=2, layers=1, num_moe_experts=256), 0)],
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(
            torch.tensor([[[0, 1, 2, 3]], [[1, 2, 2, 3]]], dtype=torch.uint8),
            2,
            1,
            bindings_u8_128,
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(
            torch.tensor([[[9, 2, 7, 2]]], dtype=torch.uint8), 1, 1, bindings_u8_128
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(
            torch.tensor([[[40000, 40000]]], dtype=torch.uint16),
            1,
            1,
            bindings_u16_65535,
        )
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(
            torch.tensor([[[300, 10, 500, 300]]], dtype=torch.uint16),
            1,
            1,
            bindings_u16_512,
        )

    # Heterogeneous num_moe_experts across layers.
    het_bindings = [
        (router(topk=2, layers=2, num_moe_experts=4), 0),
        (router(topk=2, layers=2, num_moe_experts=8), 1),
    ]
    het_ok = torch.tensor([[[0, 3], [5, 7]]], dtype=torch.uint8)
    assert validate_routes(het_ok, 1, 2, het_bindings).dtype == torch.uint8
    het_oob = torch.tensor([[[0, 4], [5, 7]]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="expert count/top-k"):
        validate_routes(het_oob, 1, 2, het_bindings)

    # Non-contiguous bound layers [0, 2] ignore unbound layers [1, 3].
    partial_bindings = [
        (router(topk=2, layers=4, num_moe_experts=8), 0),
        (router(topk=2, layers=4, num_moe_experts=8), 2),
    ]
    partial_ok = torch.tensor(
        [[[0, 1], [99, 99], [6, 7], [200, 200]]], dtype=torch.uint8
    )
    assert validate_routes(partial_ok, 1, 4, partial_bindings).dtype == torch.uint8
    partial_dup = torch.tensor(
        [[[0, 1], [99, 99], [6, 6], [200, 200]]], dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(partial_dup, 1, 4, partial_bindings)


def test_prepare_routes_compact_dtypes_emit_exact_int64_targets():
    tokens = [torch.tensor([1, 2, 3]), torch.tensor([1, 2, 4])]
    packed = prefix_tree_pack(tokens, max_depth=2)
    prepared = SimpleNamespace(
        token_uids=torch.tensor([[2, 0, -1, 3, 1]]),
        attention_state=SimpleNamespace(
            gdn_execution_plan=SimpleNamespace(gdn_token_indices=[3, 0, 1])
        ),
    )

    # Compact uint8 routes (with values up to 255).
    u8_routes = [
        torch.tensor([[[0, 255]], [[1, 200]], [[2, 100]]], dtype=torch.uint8),
        torch.tensor([[[9, 8]], [[7, 6]], [[50, 254]]], dtype=torch.uint8),
    ]
    u8_items = [
        _ForwardItem(ForwardInput(input_tokens=t), t, None, r)
        for t, r in zip(tokens, u8_routes)
    ]
    binding_u8 = router(topk=2, num_moe_experts=256)
    ctx_u8 = prepare_routes(
        u8_items, packed, prepared, [(binding_u8, 0)], "cpu", total_layers=1
    )
    assert ctx_u8 is not None
    attn_u8 = ctx_u8.targets[id(binding_u8)]["attention"]
    gdn_u8 = ctx_u8.targets[id(binding_u8)]["gdn"]
    assert attn_u8.dtype == torch.int64
    assert gdn_u8.dtype == torch.int64
    assert attn_u8.tolist() == [[2, 100], [0, 255], [0, 1], [50, 254], [1, 200]]
    assert gdn_u8.tolist() == [[50, 254], [0, 255], [1, 200]]

    # Compact uint16 routes (including values > 32767) and mixed uint8 + uint16 items.
    u16_routes = [
        torch.tensor(
            [[[0, 65534]], [[40000, 500]], [[32768, 257]]], dtype=torch.uint16
        ),
        torch.tensor([[[9, 8]], [[7, 6]], [[60000, 40001]]], dtype=torch.uint16),
    ]
    for route_pair in (u16_routes, [u8_routes[0], u16_routes[1]]):
        items = [
            _ForwardItem(ForwardInput(input_tokens=t), t, None, r)
            for t, r in zip(tokens, route_pair)
        ]
        binding_u16 = router(topk=2, num_moe_experts=65535)
        ctx = prepare_routes(
            items, packed, prepared, [(binding_u16, 0)], "cpu", total_layers=1
        )
        assert ctx is not None
        attn = ctx.targets[id(binding_u16)]["attention"]
        gdn = ctx.targets[id(binding_u16)]["gdn"]
        assert attn.dtype == torch.int64
        assert gdn.dtype == torch.int64
        expected_seq0 = route_pair[0].to(dtype=torch.int64)
        expected_seq1 = route_pair[1].to(dtype=torch.int64)
        assert attn.tolist() == [
            expected_seq0[2, 0].tolist(),
            expected_seq0[0, 0].tolist(),
            [0, 1],
            expected_seq1[2, 0].tolist(),
            expected_seq0[1, 0].tolist(),
        ]
        assert gdn.tolist() == [
            expected_seq1[2, 0].tolist(),
            expected_seq0[0, 0].tolist(),
            expected_seq0[1, 0].tolist(),
        ]


class _FakeGPT(torch.nn.Module):
    def __init__(self, *, hidden_size: int = 8, vocab_size: int = 32, layers: int = 2):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros((), dtype=torch.float16))
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_layers=layers,
            padded_vocab_size=vocab_size,
        )
        self.decoder = object()

    def _preprocess(self, *args: object, **kwargs: object) -> None:
        return None


def _make_routed_rank(
    monkeypatch: pytest.MonkeyPatch,
    *,
    packed_budget: int,
    layers: int = 2,
    topk: int = 2,
    num_moe_experts: int = 256,
) -> tuple[TrainerRank, list[dict[int, torch.Tensor]]]:
    runtime = cast(
        Any,
        SimpleNamespace(
            model=[_FakeGPT(layers=layers)],
            optimizer=None,
            provider=SimpleNamespace(hidden_size=8, num_layers=layers),
            model_support_handler=SimpleNamespace(build_gdn_execution_spec=False),
        ),
    )
    rank = TrainerRank(runtime)
    rank._routing_bindings = [
        (router(topk=topk, layers=layers, num_moe_experts=num_moe_experts), layer)
        for layer in range(layers)
    ]
    monkeypatch.setattr(rank, "_dp_rank_and_size", lambda: (0, 1))
    monkeypatch.setattr(rank, "_all_ranks_have_memory_profile", lambda **_kwargs: True)
    # Force width-search probes to materialize via _plan_flat_forward (as happens
    # under CP/GDN/unprofiled workloads) so repeated probes exercise the cache.
    monkeypatch.setattr(rank, "_estimate_flat_forward", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        rank,
        "_estimate_required_memory_bytes_from_values",
        lambda *, packed_tokens, **_kwargs: packed_tokens,
    )
    monkeypatch.setattr(
        rank,
        "_memory_check_required",
        lambda required, *, sync_across_dp=False: _MemoryCheck(
            required, packed_budget, required <= packed_budget
        ),
    )
    executed_routes: list[dict[int, torch.Tensor]] = []

    def run(plan: Any, **_kwargs: Any) -> tuple[list[ForwardOutput], None]:
        wave_routes: dict[int, torch.Tensor] = {}
        outputs: list[ForwardOutput] = [
            ForwardOutput(None, None, None, None) for _ in range(plan.request_count)
        ]
        for group in plan.groups:
            for req_idx, item in zip(group.request_indices, group.items, strict=True):
                assert item.routed_experts is not None
                wave_routes[id(item.request)] = item.routed_experts.clone()
                outputs[req_idx] = ForwardOutput(
                    item.input_ids[-1:].to(dtype=torch.float32), None, None, None
                )
        executed_routes.append(wave_routes)
        return outputs, None

    monkeypatch.setattr(rank, "_run_flat_plan_with_memory_tracking", run)
    return rank, executed_routes


def test_forward_micro_batches_validates_routes_once_across_width_probes(
    monkeypatch: pytest.MonkeyPatch,
):
    # 8 distinct unshared sequences of length 10; budget 35 fits width 3 (30 tokens),
    # forcing width probes 1 -> 2 -> 4 (fail) -> 3 (fit) on wave 0, plus subsequent waves.
    rank, executed_routes = _make_routed_rank(monkeypatch, packed_budget=35)
    requests = [
        ForwardInput(
            input_tokens=torch.arange(i * 100, i * 100 + 10, dtype=torch.long),
            target_tokens=torch.arange(i * 100, i * 100 + 10, dtype=torch.long),
            routed_experts=torch.tensor(
                [[[i * 2 + 1, i * 2 + 2], [i * 2 + 3, i * 2 + 4]]] * 10,
                dtype=torch.uint8,
            ),
        )
        for i in range(8)
    ]
    expected_by_id = {
        id(req): req.routed_experts.clone()
        for req in requests
        if req.routed_experts is not None
    }

    validate_calls = 0
    original_validate = routed_experts_mod.validate_routes

    def spy_validate(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal validate_calls
        validate_calls += 1
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(routed_experts_mod, "validate_routes", spy_validate)

    plan_calls = 0
    original_plan = rank._plan_flat_forward

    def spy_plan(*args: Any, **kwargs: Any) -> Any:
        nonlocal plan_calls
        plan_calls += 1
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(rank, "_plan_flat_forward", spy_plan)

    waves = []
    for wave_idx, batch in enumerate(rank.forward_micro_batches(requests)):
        waves.append(batch)
        if wave_idx == 0:
            # Mutating inputs mid-iteration must not corrupt owned snapshots
            # cached for later waves.
            for req in requests:
                assert req.routed_experts is not None
                req.routed_experts.fill_(0)

    assert len(waves) >= 2
    assert plan_calls >= 5
    # Every request was validated at most once despite multiple width-search probes.
    assert validate_calls == len(requests)
    assert "_forward_item_cache" not in rank.__dict__

    seen_ids: set[int] = set()
    for wave_map in executed_routes:
        for req_id, routes in wave_map.items():
            seen_ids.add(req_id)
            assert routes.dtype == torch.uint8
            assert torch.equal(routes, expected_by_id[req_id])
    assert seen_ids == set(expected_by_id)

    # Direct callers of _plan_flat_forward outside _forward_micro_batches still
    # validate freshly (no stale cache retained).
    fresh_req = ForwardInput(
        input_tokens=torch.arange(10, dtype=torch.long),
        target_tokens=torch.arange(10, dtype=torch.long),
        routed_experts=torch.tensor([[[1, 2], [3, 4]]] * 10, dtype=torch.uint8),
    )
    rank._plan_flat_forward([fresh_req])
    assert validate_calls == len(requests) + 1

    # Early generator close also cleans up cache state.
    fresh_batch_reqs = [
        ForwardInput(
            input_tokens=torch.arange(i * 50, i * 50 + 10, dtype=torch.long),
            target_tokens=torch.arange(i * 50, i * 50 + 10, dtype=torch.long),
            routed_experts=torch.tensor([[[1, 2], [3, 4]]] * 10, dtype=torch.uint8),
        )
        for i in range(6)
    ]
    gen = rank.forward_micro_batches(fresh_batch_reqs)
    first_wave = next(gen)
    assert first_wave.stats.global_count < len(fresh_batch_reqs)
    gen.close()
    assert "_forward_item_cache" not in rank.__dict__


def test_dp_rank_forward_validates_routes_once_across_split_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    # 4 unshared sequences of 10 tokens (40 total); budget 25 with zero retained
    # output bytes forces cost-optimal (fail) -> memory-minimal (fail) ->
    # 2-subforward split ladder (fit).
    rank, _executed = _make_routed_rank(monkeypatch, packed_budget=25)
    monkeypatch.setattr(rank, "_estimate_group_request_output_bytes", lambda _reqs: 0)
    monkeypatch.setattr(rank, "_retained_memory_bytes", lambda *_a, **_kw: 0)
    monkeypatch.setattr(rank, "_checkpoint_memory_floor", lambda *_a, **_kw: (0, 0))
    requests = [
        ForwardInput(
            input_tokens=torch.arange(i * 100, i * 100 + 10, dtype=torch.long),
            target_tokens=torch.arange(i * 100, i * 100 + 10, dtype=torch.long),
            routed_experts=torch.tensor(
                [[[i + 1, i + 2], [i + 3, i + 4]]] * 10, dtype=torch.uint8
            ),
            no_grad=True,
        )
        for i in range(4)
    ]

    validate_calls = 0
    original_validate = routed_experts_mod.validate_routes

    def spy_validate(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal validate_calls
        validate_calls += 1
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(routed_experts_mod, "validate_routes", spy_validate)

    plan_calls = 0
    original_plan = rank._plan_flat_forward

    def spy_plan(*args: Any, **kwargs: Any) -> Any:
        nonlocal plan_calls
        plan_calls += 1
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(rank, "_plan_flat_forward", spy_plan)

    outputs = rank.dp_rank_forward(requests)
    assert len(outputs) == len(requests)
    # Cost-optimal + memory-minimal + 2 split subforwards = at least 4 _plan_flat_forward calls.
    assert plan_calls >= 4
    assert validate_calls == len(requests)
    assert "_forward_item_cache" not in rank.__dict__


def test_validate_routes_compact_uint8_cpu_microbenchmark():
    tokens, layers, topk, chunk_size = 7100, 40, 8, 36
    bindings = [
        (router(topk=topk, layers=layers, num_moe_experts=256), layer)
        for layer in range(layers)
    ]
    base = (
        torch.arange(topk, dtype=torch.uint8).view(1, 1, topk)
        + torch.arange(layers, dtype=torch.uint8).view(1, layers, 1) * 4
    )
    # Unsorted permutation across top-k so the full vectorized sort path executes.
    unsorted_row = base[..., [5, 2, 7, 0, 4, 1, 6, 3]].expand(tokens, layers, topk)
    chunk = [unsorted_row.contiguous() for _ in range(chunk_size)]

    # Warmup once, then time all 36 datums of [7100, 40, 8] uint8.
    warm = validate_routes(chunk[0], tokens, layers, bindings)
    assert warm.dtype == torch.uint8

    started = time.perf_counter()
    for routes in chunk:
        owned = validate_routes(routes, tokens, layers, bindings)
        assert owned.dtype == torch.uint8
    elapsed_s = time.perf_counter() - started
    # Conservative ceiling so CI stays non-flaky while catching regressions to
    # int64 widening + 40-layer Python strided loops.
    assert elapsed_s < 1.0


@pytest.mark.parametrize("topk", [4, 8])
def test_validate_routes_swar_u8_exhaustive_pairs_and_boundaries(topk: int):
    bindings = [
        (router(topk=topk, layers=2, num_moe_experts=256), layer) for layer in range(2)
    ]
    # Boundary expert IDs covering 0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff in unsorted order.
    distinct_row = (
        [0xFF, 0x00, 0x80, 0x7F, 0xFE, 0x01, 0x40, 0xBF]
        if topk == 8
        else [0xFF, 0x00, 0x80, 0x7F]
    )
    valid = torch.tensor(
        [[distinct_row, list(reversed(distinct_row))]], dtype=torch.uint8
    )
    owned = validate_routes(valid, 1, 2, bindings)
    assert owned.dtype == torch.uint8
    assert torch.equal(owned, valid)

    # Every distinct pair (i, j) with 0 <= i < j < topk must be caught as a duplicate.
    for i in range(topk):
        for j in range(i + 1, topk):
            bad_row = list(distinct_row)
            bad_row[j] = bad_row[i]
            bad = torch.tensor([[distinct_row, bad_row]], dtype=torch.uint8)
            with pytest.raises(ValueError, match="duplicate"):
                validate_routes(bad, 1, 2, bindings)

    # Non-contiguous dense-prefix layer slice (e.g. GLM-5.3) also uses SWAR cleanly.
    dense_prefix_bindings = [
        (router(topk=topk, layers=3, num_moe_experts=256), layer) for layer in (1, 2)
    ]
    dense_ok = torch.tensor(
        [[[0] * topk, distinct_row, list(reversed(distinct_row))]], dtype=torch.uint8
    )
    assert torch.equal(validate_routes(dense_ok, 1, 3, dense_prefix_bindings), dense_ok)
    dup_row = list(distinct_row)
    dup_row[-1] = dup_row[0]
    dense_bad = torch.tensor([[[0] * topk, distinct_row, dup_row]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(dense_bad, 1, 3, dense_prefix_bindings)


def test_forward_micro_batches_shared_prefix_route_validation_parity(
    monkeypatch: pytest.MonkeyPatch,
):
    rank, executed_routes = _make_routed_rank(monkeypatch, packed_budget=1000)
    prompt_tokens = torch.arange(100, 180, dtype=torch.long)
    prompt_routes = torch.tensor([[[7, 2], [5, 1]]] * 80, dtype=torch.uint8)
    requests = [
        ForwardInput(
            input_tokens=torch.cat(
                [
                    prompt_tokens,
                    torch.arange(1000 + i * 10, 1000 + i * 10 + 10, dtype=torch.long),
                ]
            ),
            target_tokens=torch.arange(90, dtype=torch.long),
            routed_experts=torch.cat(
                [
                    prompt_routes,
                    torch.tensor([[[6, 3], [4, 0]]] * 10, dtype=torch.uint8),
                ],
                dim=0,
            ),
        )
        for i in range(4)
    ]
    expected = [
        req.routed_experts.clone() for req in requests if req.routed_experts is not None
    ]
    for _ in rank.forward_micro_batches(requests):
        for req in requests:
            assert req.routed_experts is not None
            req.routed_experts.fill_(0)
    assert "_route_prefix_cache" not in rank.__dict__
    assert len(executed_routes) == 1
    for req, exp in zip(requests, expected, strict=True):
        assert torch.equal(executed_routes[0][id(req)], exp)

    # A duplicate hidden inside the shared prompt region of a later rollout must still fail.
    bad_prefix_routes = torch.cat(
        [
            prompt_routes.clone(),
            torch.tensor([[[6, 3], [4, 0]]] * 10, dtype=torch.uint8),
        ],
        dim=0,
    )
    bad_prefix_routes[42, 1, 1] = bad_prefix_routes[42, 1, 0]
    ok_req = ForwardInput(
        input_tokens=torch.cat(
            [prompt_tokens, torch.arange(2000, 2010, dtype=torch.long)]
        ),
        target_tokens=torch.arange(90, dtype=torch.long),
        routed_experts=torch.cat(
            [
                prompt_routes.clone(),
                torch.tensor([[[6, 3], [4, 0]]] * 10, dtype=torch.uint8),
            ],
            dim=0,
        ),
    )
    bad_prefix_req = ForwardInput(
        input_tokens=torch.cat(
            [prompt_tokens, torch.arange(2010, 2020, dtype=torch.long)]
        ),
        target_tokens=torch.arange(90, dtype=torch.long),
        routed_experts=bad_prefix_routes,
    )
    with pytest.raises(ValueError, match="duplicate"):
        list(rank.forward_micro_batches([ok_req, bad_prefix_req]))
    assert "_route_prefix_cache" not in rank.__dict__

    # A duplicate in the unshared completion tail must also still fail.
    bad_tail_routes = torch.cat(
        [
            prompt_routes.clone(),
            torch.tensor([[[6, 3], [4, 0]]] * 10, dtype=torch.uint8),
        ],
        dim=0,
    )
    bad_tail_routes[85, 0, 1] = bad_tail_routes[85, 0, 0]
    bad_tail_req = ForwardInput(
        input_tokens=torch.cat(
            [prompt_tokens, torch.arange(2020, 2030, dtype=torch.long)]
        ),
        target_tokens=torch.arange(90, dtype=torch.long),
        routed_experts=bad_tail_routes,
    )
    with pytest.raises(ValueError, match="duplicate"):
        list(rank.forward_micro_batches([ok_req, bad_tail_req]))
    assert "_route_prefix_cache" not in rank.__dict__
