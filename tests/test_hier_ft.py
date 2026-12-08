import torch

from model.config import LossParams, ModelConfig, NNUEConfig
from model.modules.feature_transformer.composed_feature_transformer import (
    ComposedFeatureTransformer,
)
from model.modules.features import get_feature_cls
from model.nnue import NNUE
from model.optimizers.config import OptimizerConfig
from model.quantize import QuantizationConfig, QuantizationManager


def test_hier_ft_coalesce_and_export_exact():
    feature_cls = get_feature_cls("Full_Threats+PP_3Wide+K32H3^")
    qm = QuantizationManager(QuantizationConfig())
    ft = ComposedFeatureTransformer(feature_cls, 64, qm, hier_factors=True)

    torch.manual_seed(0)
    with torch.no_grad():
        for p in ft.parameters():
            p.uniform_(-0.2, 0.2)

    export_before = [f.get_export_weights().clone() for f in ft.features]
    merged_before = torch.cat([f.merged_weight() for f in ft.features], dim=0).clone()

    ft.coalesce()

    for f, wb in zip(ft.features, export_before):
        for vw, _ in f.virtual_factors():
            assert torch.all(vw == 0)
        assert torch.allclose(f.get_export_weights(), wb, atol=1e-6)

    merged_after = torch.cat([f.merged_weight() for f in ft.features], dim=0)
    assert torch.allclose(merged_after, merged_before, atol=1e-6)


def test_hier_ft_param_group_lrs():
    cfg = NNUEConfig(
        features="Full_Threats+PP_3Wide+K32H3^",
        model_config=ModelConfig(
            L1=64,
            L2=16,
            ft_hier_factors=True,
            ls_keys="piececount:queen:pawnhalf:manyoffi",
            ls_factors="piececount+queen:pawnhalf:manyoffi",
        ),
        optimizer_config=OptimizerConfig(
            lr=4e-4,
            ft_bucket_lr_mult=0.25,
            threat_lr_mult=0.32,
            hier_virtual_lr_mult=0.15,
            ft_weight_decay=0.02,
            virtual_ft_weight_decay=0.02,
        ),
        loss_params=LossParams(),
    )
    m = NNUE(cfg)
    opt = m.configure_optimizers()[0][0]
    lr_by_param = {
        id(p): g["lr"] for g in opt.param_groups for p in g["params"]
    }
    ft = m.model.input
    k32 = next(f for f in ft.features if type(f).__name__ == "K32H3")
    th = next(f for f in ft.features if type(f).__name__ == "FullThreats")
    pp = next(f for f in ft.features if type(f).__name__ == "PP3Wide")

    assert abs(lr_by_param[id(k32.weight)] - 4e-4 * 0.25) < 1e-12
    assert abs(lr_by_param[id(k32.virtual_weight)] - 4e-4 * 0.70) < 1e-12
    assert abs(lr_by_param[id(k32.virtual_king_weight)] - 4e-4 * 0.15) < 1e-12
    assert abs(lr_by_param[id(k32.virtual_block_weight)] - 4e-4 * 0.15) < 1e-12
    assert abs(lr_by_param[id(th.weight)] - 4e-4 * 0.32) < 1e-12
    for vw, _ in th.virtual_factors():
        assert abs(lr_by_param[id(vw)] - 4e-4 * 0.32 * 0.15) < 1e-12
    assert abs(lr_by_param[id(pp.weight)] - 4e-4 * 1.0) < 1e-12
    for vw, _ in pp.virtual_factors():
        assert abs(lr_by_param[id(vw)] - 4e-4 * 0.15) < 1e-12
