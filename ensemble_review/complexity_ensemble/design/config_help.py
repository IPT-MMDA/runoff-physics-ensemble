"""Contextual help for experiment configuration controls."""


_CONFIG_HELP = {
    "complexity_method": (
        "Complexity routing method",
        "Morse scores the wetness/flow potential gradient. PH measures persistent "
        "loops in a delay embedding of past discharge. Takens scores the effective "
        "covariance dimension of that embedding; it is a geometric proxy, not a "
        "true attractor-dimension estimate. Lyapunov estimates the divergence of "
        "similar historical trajectories. PH, Takens, and Lyapunov use only past "
        "discharge, normalized within each window. Larger scores favor the complex "
        "expert; invalid estimates fall back to the simple expert. PH requires "
        "the optional ripser dependency. Routing history must cover the model "
        "sequence and embedding; Lyapunov additionally needs enough history for "
        "its fit and neighbor exclusion. These settings affect soft/hard routing "
        "and distillation.",
    ),
    "dates": (
        "Train, validation, and test dates",
        "Choose three ordered, non-overlapping date ranges. Training fits the models; "
        "validation is used for model selection or blend weights where applicable; "
        "test dates are held out for the reported evaluation.",
    ),
    "approach": (
        "Training and prediction approach",
        "Soft routing blends the two experts using a complexity score; hard routing "
        "selects one. Distillation trains a complex teacher, transfers its predictions "
        "to the simple expert, then jointly fine-tunes. No routing uses only the "
        "complex expert. Static 50/50 averages independently trained experts. "
        "OOD fallback uses the simple expert for inputs flagged as out of distribution. "
        "MoE / learned gate trains an input-dependent neural gate jointly with "
        "both experts, without complexity scores. Its hidden size and optional "
        "balancing target are separate controls; Routing weight controls balancing. "
        "Stacking learns a fixed blend weight from validation data and requires "
        "prediction targets in the training scope.",
    ),
    "complex_expert": (
        "Complex expert",
        "PINNMamba uses wave activations. Classical Mamba uses causal depthwise "
        "convolution and SiLU gating. LightMamba splits hidden channels across two "
        "Mamba paths, normalizes each history window, and keeps its mean and scale "
        "available to the prediction head. Its hidden size must be even. These "
        "models process the input history as a sequence. MLP uses a feed-forward "
        "network on the flattened history. All predict daily discharge and can "
        "use basin attributes.",
    ),
    "simple_expert": (
        "Simple expert",
        "RBF uses radial basis functions; Fourier uses sinusoidal features. Both "
        "are smaller alternatives to the complex expert and predict daily discharge.",
    ),
    "physics_backbone": (
        "Physics backbone",
        "Linear reservoir constrains the change in discharge. HBV and GR4J + "
        "CemaNeige add an auxiliary neural state predictor and penalize residuals "
        "of their daily storage, snow and routing equations plus the discharge "
        "relation. They require precipitation, temperature and PET. Target-day "
        "weather enters the loss and diagnostic only; forecast inputs still end "
        "on the previous day. Physics weight controls the loss strength.",
    ),

}


def config_info(gr, setting: str):
    """Render the same information popup used for dataset help."""
    title, explanation = _CONFIG_HELP[setting]
    button = gr.Button("ⓘ", size="sm", variant="secondary", min_width=40, scale=0)
    button.click(
        lambda: gr.Info(explanation, title=title, duration=None),
        inputs=None,
        outputs=None,
        show_progress="hidden",
    )
    return button
