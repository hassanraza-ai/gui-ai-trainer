# 03 · Learning and low-resource support

The browser practice games use compact policies. The Linux companion handles game-window observations. Keep algorithm labels specific to the runtime that executes them.

- Auto picks a small method using the profile and action layout. Explain the selection. Support tabular Q-learning, a population of neural controllers selected by episode reward, and imitation from deliberate demonstrations. Make demonstration corrections reusable during playback or reinforcement learning.
- Provide opt-in local PyTorch methods. DQN uses replay and a target network. PPO uses rollouts and a clipped policy update. Soft actor-critic uses two critics, entropy and a continuous one-dimensional steering action mapped to directional input. Make unsupported layouts explicit. Keep playback free from exploratory actions and gradient updates.
- Lite starts with an 84 × 84 grayscale view, compact pooled features, bounded history and CPU processing. Balanced and Performance increase sampling or model size. Use an accelerator only when available and requested. Make heavy dependencies optional and fail with clear instructions. Avoid saving raw user frames.
- Provide checkpoint save and restore with shape and size checks, no arbitrary executable serialization, no silent cross-game loads. Document limitations of restarting optimizer state. Track reward, actions, training samples and runs. Test deterministic inference, nonfinite data, terminal boundaries, meaningful changes after updates, memory bounds and optional deep methods on CPU.
