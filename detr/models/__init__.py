# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from .detr_vae import build as build_vae
from .detr_vae import build_cnnmlp as build_cnnmlp

def build_ACT_model(args):
    if getattr(args, "use_force_model", False):
        from .detr_vae_ft import build as build_ft
        return build_ft(args)
    return build_vae(args)

def build_CNNMLP_model(args):
    return build_cnnmlp(args)
