from __future__ import annotations

import copy
import logging
import torch
from torch import nn
from backbone.linears import SimpleLinear
import timm

def resolve_backbone_config(backbone_type: str) -> tuple[str, bool]:
    name = backbone_type.lower()
    mapping = {
        "pretrained_vit_b16_224": ("vit_base_patch16_224", True),
        "vit_base_patch16_224": ("vit_base_patch16_224", True),
        "vit_base_patch16_224_untrained": ("vit_base_patch16_224", False),
        "pretrained_vit_b16_224_in21k": ("vit_base_patch16_224_in21k", True),
        "vit_base_patch16_224_in21k": ("vit_base_patch16_224_in21k", True),
        "vit_base_patch16_224_in21k_untrained": ("vit_base_patch16_224_in21k", False),
        "pretrained_vit_s16_224": ("vit_small_patch16_224", True),
        "vit_small_patch16_224": ("vit_small_patch16_224", True),
        "vit_small_patch16_224_untrained": ("vit_small_patch16_224", False),
        "resnet18_untrained": ("resnet18", False),
        "resnet50_untrained": ("resnet50", False),
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise NotImplementedError("Unknown type {}".format(name)) from exc


def get_backbone(args, pretrained=False):
    model_name, use_pretrained = resolve_backbone_config(args["backbone_type"])
    model = timm.create_model(model_name, pretrained=use_pretrained, num_classes=0)
    feature_dim = getattr(model, "num_features", None)
    if feature_dim is None:
        feature_dim = getattr(model, "embed_dim", None)
    if feature_dim is None:
        raise ValueError(
            "Backbone {} does not expose num_features or embed_dim".format(model_name)
        )
    model.out_dim = int(feature_dim)
    return model.eval()


class BaseNet(nn.Module):
    def __init__(self, args, pretrained):
        super(BaseNet, self).__init__()

        self.backbone = get_backbone(args, pretrained)
        self.fc = None
        self._device = args["device"][0]

        if 'resnet' in args['backbone_type']:
            self.model_type = 'cnn'
        else:
            self.model_type = 'vit'

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def extract_vector(self, x):
        features = self.backbone(x)
        if isinstance(features, dict):
            features = features.get(
                "features",
                features.get("pre_logits", features.get("x")),
            )
        elif isinstance(features, (tuple, list)):
            features = features[-1]
        if features is None:
            raise RuntimeError(
                "Backbone {} did not return a feature tensor".format(
                    type(self.backbone).__name__
                )
            )
        if features.dim() > 2:
            features = features.flatten(start_dim=1)
        return features

    def forward(self, x):
        features = self.extract_vector(x)
        out = self.fc(features)
        out.update({"features": features})
        return out

    def update_fc(self, nb_classes):
        pass

    def generate_fc(self, in_dim, out_dim):
        pass

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self


class IncrementalNetOnline(BaseNet):
    def __init__(self, args, pretrained, gradcam=False):
        super().__init__(args, pretrained)
        self.gradcam = gradcam
        if hasattr(self, "gradcam") and self.gradcam:
            self._gradcam_hooks = [None, None]
            self.set_gradcam_hook()

    def update_fc(self, nb_classes):
        fc = self.generate_fc(self.feature_dim, nb_classes)
        if self.fc is not None:
            nb_output = self.fc.out_features
            weight = copy.deepcopy(self.fc.weight.data)
            bias = copy.deepcopy(self.fc.bias.data)
            fc.weight.data[:nb_output] = weight
            fc.bias.data[:nb_output] = bias

        del self.fc
        self.fc = fc

    def weight_align(self, increment):
        weights = self.fc.weight.data
        newnorm = torch.norm(weights[-increment:, :], p=2, dim=1)
        oldnorm = torch.norm(weights[:-increment, :], p=2, dim=1)
        meannew = torch.mean(newnorm)
        meanold = torch.mean(oldnorm)
        gamma = meanold / meannew
        print("alignweights,gamma=", gamma)
        self.fc.weight.data[-increment:, :] *= gamma

    def generate_fc(self, in_dim, out_dim):
        fc = SimpleLinear(in_dim, out_dim)
        return fc

    def forward(self, x):
        features = self.extract_vector(x)
        out = self.fc(features)
        out.update({"features": features})

        if hasattr(self, "gradcam") and self.gradcam:
            out["gradcam_gradients"] = self._gradcam_gradients
            out["gradcam_activations"] = self._gradcam_activations
        return out

    def unset_gradcam_hook(self):
        self._gradcam_hooks[0].remove()
        self._gradcam_hooks[1].remove()
        self._gradcam_hooks[0] = None
        self._gradcam_hooks[1] = None
        self._gradcam_gradients, self._gradcam_activations = [None], [None]

    def set_gradcam_hook(self):
        self._gradcam_gradients, self._gradcam_activations = [None], [None]

        def backward_hook(module, grad_input, grad_output):
            self._gradcam_gradients[0] = grad_output[0]
            return None

        def forward_hook(module, input, output):
            self._gradcam_activations[0] = output
            return None

        self._gradcam_hooks[0] = self.backbone.last_conv.register_backward_hook(
            backward_hook
        )
        self._gradcam_hooks[1] = self.backbone.last_conv.register_forward_hook(
            forward_hook
        )
