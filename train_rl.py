# rl_agent/train_rl.py
import os
import random
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from rl_agent.env import SliceSelectEnv
from rl_agent.ppo_agent import PolicyNet, ValueNet
from tqdm import tqdm
import pandas as pd

DATA_FEAT_DIR = r"C:\KidneyTumor_EnhancedProject\data\instance_features"
LABELS_CSV = r"C:\KidneyTumor_EnhancedProject\data\labels.csv"
MIL_WEIGHTS = None  # optionally path to full mil model to compute reward more exactly
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K = 20  # number of slices to select (Option B)

# PPO hyperparams (kept small for testing)
LR = 3e-4
GAMMA = 0.99
LAMBDA = 0.95
EPS_CLIP = 0.2
PPO_EPOCHS = 4
BATCH_UPDATES = 4
ENT_COEF = 0.01
VF_COEF = 0.5

def load_cases():
    df = pd.read_csv(LABELS_CSV)
    df.columns = [c.strip() for c in df.columns]
    cases = []
    for _, row in df.iterrows():
        case_id = row["PatientID"]
        feats_path = os.path.join(DATA_FEAT_DIR, f"{case_id}_feats.npy")
        if os.path.exists(feats_path):
            cases.append((case_id, feats_path, int(row["Label"])))
    return cases

def select_action(policy_net, feats_np, selected_mask):
    feats = torch.tensor(feats_np, dtype=torch.float32, device=DEVICE)
    mask = torch.tensor(selected_mask, dtype=torch.float32, device=DEVICE)
    logits = policy_net(feats, mask)  # [N]
    probs = torch.softmax(logits, dim=0)
    m = torch.distributions.Categorical(probs)
    action = m.sample().item()
    logp = m.log_prob(torch.tensor(action, device=DEVICE)).item()
    entropy = m.entropy().item()
    return action, logp, entropy, logits.detach().cpu().numpy()

def compute_gae(rewards, values, gamma=GAMMA, lam=LAMBDA):
    advs = []
    gae = 0
    values = values + [0]
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t+1] - values[t]
        gae = delta + gamma * lam * gae
        advs.insert(0, gae)
    return advs

def ppo_update(policy_net, value_net, opt_policy, opt_value, obs_feats, obs_masks, actions, old_logps, returns, advantages):
    # Convert to tensors
    # We will do several epochs of optimization over the collected episode
    for _ in range(PPO_EPOCHS):
        for i in range(len(actions)):
            feats = torch.tensor(obs_feats[i], dtype=torch.float32, device=DEVICE)
            mask = torch.tensor(obs_masks[i], dtype=torch.float32, device=DEVICE)
            action = actions[i]
            old_logp = old_logps[i]
            adv = torch.tensor(advantages[i], dtype=torch.float32, device=DEVICE)
            ret = torch.tensor(returns[i], dtype=torch.float32, device=DEVICE)

            logits = policy_net(feats, mask)
            probs = torch.softmax(logits, dim=0)
            dist = torch.distributions.Categorical(probs)
            logp = dist.log_prob(torch.tensor(action, device=DEVICE))
            ratio = torch.exp(logp - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - EPS_CLIP, 1.0 + EPS_CLIP) * adv
            policy_loss = -torch.min(surr1, surr2)
            entropy = dist.entropy().mean()

            opt_policy.zero_grad()
            (policy_loss - ENT_COEF * entropy).backward()
            opt_policy.step()

            # value loss
            val = value_net(feats, mask)
            value_loss = VF_COEF * (ret - val).pow(2).mean()
            opt_value.zero_grad()
            value_loss.backward()
            opt_value.step()

def train(num_iters=200):
    cases = load_cases()
    print("Loaded cases:", len(cases))
    policy_net = PolicyNet(feat_dim=512).to(DEVICE)
    value_net = ValueNet(feat_dim=512).to(DEVICE)
    opt_policy = optim.Adam(policy_net.parameters(), lr=LR)
    opt_value = optim.Adam(value_net.parameters(), lr=LR)

    for it in range(num_iters):
        # sample an episode (one case)
        case_id, feats_path, label = random.choice(cases)
        env = SliceSelectEnv(feats_path, label, k=K, device=DEVICE, mil_weights_path=MIL_WEIGHTS)
        obs = env.reset()
        obs_feats = []
        obs_masks = []
        actions = []
        logps = []
        rewards = []
        values = []

        done = False
        # Rollout up to K steps
        while not done:
            feats = obs["feats"]  # np (N,D)
            mask = obs["mask"]    # np (N,)
            # value estimate
            feats_t = torch.tensor(feats, dtype=torch.float32, device=DEVICE)
            mask_t = torch.tensor(mask, dtype=torch.float32, device=DEVICE)
            val = value_net(feats_t, mask_t).item()
            action, logp, entropy, _ = select_action(policy_net, feats, mask)
            obs_feats.append(feats)
            obs_masks.append(mask)
            actions.append(action)
            logps.append(logp)
            values.append(val)

            obs, r, done, info = env.step(action)
            rewards.append(r)

        # compute returns and advantages
        advs = compute_gae(rewards, values)
        returns = [ad + v for ad, v in zip(advs, values)]

        # normalize advantages
        advs = np.array(advs)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        advantages = advs.tolist()

        # perform PPO update using single-episode data (small)
        ppo_update(policy_net, value_net, opt_policy, opt_value, obs_feats, obs_masks, actions, logps, returns, advantages)

        # report
        avg_reward = sum(rewards)
        if it % 10 == 0:
            print(f"Iter {it}/{num_iters} | Case {case_id} | Label {label} | Reward {avg_reward:.4f}")

    # save final policy
    torch.save(policy_net.state_dict(), "rl_policy_final.pth")
    torch.save(value_net.state_dict(), "rl_value_final.pth")
    print("Training complete. Models saved.")

if __name__ == "__main__":
    train(num_iters=200)
