import torch
import torch.nn.functional as F


def completion_logps(model, prompt, tokens, suppressed):
    count = prompt["input_ids"].shape[1]
    inputs = {key: value for key, value in prompt.items() if key != "attention_mask"}
    inputs["input_ids"] = torch.cat((prompt["input_ids"], tokens), dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    # Only completion logits are materialized. Position count-1 predicts the first token.
    logits = model(**inputs, use_cache=False, logits_to_keep=tokens.shape[1] + 1).logits[:, :-1].float()
    if suppressed:
        logits = logits.index_fill(-1, torch.tensor(suppressed, device=logits.device), -torch.inf)
    return F.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)[0]


def advantages(rewards):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.numel() < 2 or not torch.isfinite(rewards).all():
        raise ValueError("GRPO requires at least two finite rewards")
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)


def grpo_loss(logps, old_logps, ref_logps, advantage, beta, clip):
    ratio = (logps - old_logps).exp()
    policy = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    delta = ref_logps - logps
    kl = delta.exp() - delta - 1
    return (-policy + beta * kl).mean()


def reward(text, row, kind):
    if kind == "exact":
        expected = row.get("answer")
        if not isinstance(expected, str):
            raise ValueError("Exact-match reward needs an answer string")
        return float(text.strip() == expected.strip())
    if kind == "length":
        # Smoke datasets use this explicit toy reward to exercise differing advantages.
        return -len(text.strip()) / 100
    raise ValueError(f"Unknown reward: {kind}")
