# Forge Game Lab · implementation plan

## What people will be able to do

Open Game Lab from Home or search, choose a challenge, press Train agent, watch the agent learn, and compare the result with a random player. A beginner can paint a course without writing code. A developer can describe an existing game's discrete rules and take a trained controller back to the game. Training stays in the browser and needs no GPU, account, or external service.

This is a separate, lazy-loaded tool. Preserve the existing Grid-world lab, projects, checkpoints, mobile limits, and offline shell. Use original graphics and game rules. Keep data files separate from executable code. No screen capture, third-party game automation, continuous joystick control, or arbitrary uploaded scripts.

## 1. Game engine and challenges

- Define a bounded episode, a seeded reset, observations, discrete actions, reward, terminal condition and score. Drive training, replay and evaluation through the same transitions. Record what the agent can see, what earns points, and what ends a run.
- **Sky Courier** steers a glider through changing beacon heights with lift, gravity and vertical momentum. **Switchback** steers a car along a bending road. Show the target, vehicle, progress and mistakes with distinct illustrations.
- Provide a course designer with start, finish, walls, hazards and open tiles. Make tile editing keyboard and touch accessible. Check reachability before training and let users reuse or share their course.

## 2. Learning and measurement

- Share a bounded tabular engine between Q-learning (best next action), SARSA (next action actually chosen) and first-visit Monte Carlo (discounted returns after an episode). Explain each choice. Include seeded exploration, a step limit and terminal handling. Keep evaluation independent of exploratory training.
- Use the same test seeds for a random player and a greedy agent. Show both scores, completed episodes, recent reward, progress and a reward curve. Keep recent results for comparing algorithms in the same game. Make ties and poor results visible. Do not select just the best replay.
- Offer a repeatable seed, episode budget and exploration controls. Supply useful defaults and a Lite setting. Bound memory by state and action limits, discard old frames and use a single worker. Pause when hidden, support pause, resume and stop, and terminate on exit. Respect reduced motion.

## 3. Connect your game

- Support a versioned JSON description for small deterministic, discrete games. Map named states and actions to a next state, reward and terminal flag. Give users a working example, an integration guide, an observation-to-action API and a complete train → export → play example.
- Validate file size, structure, bounds, names, transition references and numeric values. Show actionable errors. Keep the current game when an import fails. Never evaluate imported code, load URLs or render imported HTML.
- Export the game definition and a versioned agent checkpoint including settings, values and game. Restore it for replay or more training. Export a dependency-free JavaScript module for developers to run the greedy controller in their game. Document the observation convention and unknown-state behavior.

## 4. Beginner workflow and playback

- Add a prominent Home entry, command search and a direct link. Use a responsive layout, Forge themes, accessible controls and plain-language hints. Put tuning behind an optional disclosure. First run should need only one training click after opening.
- Animate a sample of the current policy during training and provide repeatable playback after completion. Clearly separate training returns, test averages and individual replay scores. Provide a way to try the controls yourself. Make errors recoverable and reset stale results when the game changes.
- Keep checkpoints explicit and portable. Keep the comparison list in memory. No changes to the .forja schema.

## 5. Evidence and delivery

- Commit the plan before implementation. Commit engine, user experience, integration, and release work in reviewable increments. Keep the main branch deployable.
- Unit tests cover seeded reproducibility, reward updates, terminal and horizon behavior, invalid inputs, checkpoint round trips, exported-controller parity and a custom game. Compare default trained policies against random on separate trials for both moving challenges and the starter course.
- Browser tests exercise training, controls, replay, course editing, custom import, bad data recovery and agent transfer on desktop and a narrow viewport. Run the existing build, test suite and Pages checks. Verify Game Lab from the public URL and report what ran and remaining limitations. Keep native Core ML independent of the browser release.
- Roll back by reverting the Game Lab integration and associated files together. Existing project data must remain usable.

Success means a new user can see a genuine improvement on the starter challenges, create a variant, and bring a trained policy back into a compatible game without installing a training framework. Results on user-designed games depend on the observations, rewards and amount of practice.
