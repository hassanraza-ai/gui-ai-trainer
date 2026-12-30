# [Live games in Forge](https://hassanraza-ai.github.io/gui-ai-trainer/#games)

![Trained agents steering on Apex Circuit and returning a ball in Reactor](play-preview.svg)

## Give the AI control

1. Choose **Apex Circuit** for a two-lap time trial or **Reactor** to break blocks with a moving paddle. Press **Watch AI learn** to see real-time practice. Turn up the speed to 4× or 12×. Each attempt updates the agent as it plays.
2. Click **Train 60 runs** for a faster start. Forge simulates the same game, tests the policy on eight fixed starts, then hands it control. **AI plays** uses what the agent has learned without updating the policy. A fresh AI gives no input until it learns.
3. Press **Play myself** to take over a running game. Hold the arrow keys, A / D or the on-screen buttons. With **Learn from my moves** enabled, each decision favors the action you demonstrate, including holding still. **AI plays** hands back the same run. Switching out of a practice batch starts a new run.
4. Inspect the steering or paddle direction, sensor lines, immediate reward, current score and completed AI practice scores. The test compares mean track segments or brick points against the no-input baseline. A good score on the fixed starts does not guarantee a win in every game.
5. **Save AI** downloads a small JSON policy. Select the matching game and use **Load AI** to continue. Save before closing, resetting or switching to Step lab. The two live games keep separate agents while the library is open. Lite rendering lowers draw frequency and runs smaller practice batches. Hiding the tab pauses the game.

The built-in games use action values for a compact set of observations. On the circuit those are the steering angle toward a track marker and the car's lateral offset. Rewards encourage forward progress and a central line. Reactor estimates where the ball will land given the side walls and uses the paddle error and travel direction. Rewards favor positioning, returns and hitting blocks. Q-learning estimates the best next action. SARSA learns from the next move the agent picks, including exploratory moves.

## Use an existing browser game

Choose **My game → Download practice game** for **Orbital Freight**. Open the download in a browser. This is a working example with its own canvas, controls and numeric score. The Forge panel observes the rendered image and sends keyboard events to the game.

For your own self-contained HTML game, choose the file, match the key layout, and optionally enter the element ID containing the numeric score. Download and open the new copy. Forge does not execute the selected HTML in the studio or upload it. The downloaded copy runs the original scripts, so use only games you trust and have permission to modify. Files that depend on relative assets, embedded script restrictions, unreadable canvas content, other origins, trusted-only input or unsupported controls may not work.

- Start the game with its normal controls. Choose **Teach** and demonstrate successful moves with the mapped keys. This mode learns from physical keystrokes in the game window.
- Choose **AI learns** for real-time practice. The first canvas is reduced to 16 × 10 brightness and motion features. A linear Q-learning agent tries keyboard actions and learns from positive or negative score changes. Use **Reward +1** and **Penalty −1** for extra feedback, or when the score is drawn on the canvas.
- **AI plays** stops exploration and weight updates. **Stop** releases the keys. **Hide** collapses the panel while keeping the controller active. Switching to another tab stops it. Restart finished games yourself.
- **Save AI** and **Load AI** use separate vision weights. Use them with the same game and key layout. This small experimental learner can struggle with complex visuals, delayed rewards and hidden objectives. It cannot drive an installed game or control another tab.

## Step lab and custom rules

Use **Step lab** for Sky Courier, Switchback, the course editor and the original JSON rules and JavaScript controller tools. [Open the step-based guide](README.md).
