# [Open Forge Game Lab](https://hassanraza-ai.github.io/gui-ai-trainer/#games)

Open **Step lab** to follow this guide. For real-time games, live AI control and the downloadable HTML game panel, use the [live games guide](LIVE.md).

## First five minutes

1. Choose **Sky Courier** or **Switchback**. Press **Play yourself** to see what one move does. The simulation waits for each decision.
2. Press **Train agent**. A worker plays batches of practice episodes. Each episode starts over and ends on success, failure or a move limit. The preview samples successive policies as training progresses. It may jump when the policy changes.
3. Compare the **Agent** and **Random** averages. Both use the same 16 seeded test scenarios with separate action randomness. The agent takes its highest-valued move without exploration. Wins count successful agent runs. The chart shows mean training reward per batch, which can include guidance bonuses and penalties.
4. Watch test run 1 with replay, speed and the move slider. Reduced-motion mode starts paused. Use **Save agent** to keep the result. To continue later, choose **Open JSON** and **Train more**. Each additional block restarts the exploration schedule and continues the saved table and episode index.
5. Switch algorithms and press **Train agent** for a fresh run. Compare recent results using equal budgets and seeds. Only the six most recent completed runs for the selected game stay in memory. Closing, importing, editing the course or switching games clears unsaved results. Stop discards the active block and retains any previous completed checkpoint.

### Practice settings

Q-learning estimates the best available next move. SARSA uses the actual next move during exploration. First-visit Monte Carlo waits for the episode to end and updates each state and action pair once using its discounted future rewards. All use a learning rate of 0.25 and discount of 0.94. Exploration starts at 35% by default and decreases linearly toward 5% of its initial rate. A tie selects the earliest listed action.

Lite mode starts at 800 episodes and yields longer between batches. Standard mode starts at 1,200. Change the budget from 40 to 5,000. A small budget can leave many states unexplored. Each run uses one CPU worker, updates the preview at most 40 times, and pauses when the tab is hidden. Choose **Resume training** after returning. The worker ends when you close the lab. No GPU or server is required.

## Build a course without code

Select **Course builder → Edit course**. Pick a brush and tap the 8 × 5 board. Place a start and finish and leave a connected path. Walls cost 1 point per collision, hazards end the episode for −8, moves cost 0.15 and reaching the flag earns 20. **Save game** downloads the layout. You can share it or open it later.

## Connect a game you made

For a small deterministic game, describe the rules in a JSON file. Give the agent a different state name for every situation requiring a different decision. If it needs to remember having a key, include that fact in the state. Use **Your game → Save game** for this example.

```json
{
  "format": "forge-game-1",
  "game": {
    "kind": "custom",
    "name": "Crystal vault",
    "actions": ["Take key", "Open door"],
    "states": [
      { "name": "Courtyard", "moves": [[1, 1, "play"], [0, -4, "loss"]] },
      { "name": "Holding key", "moves": [[1, -1, "play"], [1, 10, "win"]] }
    ]
  }
}
```

- State 0 starts each run. Each state has exactly one move per action, in action order. A move lists the next state index starting at zero, a reward between −100 and 100, then `play`, `win` or `loss`. Terminal moves still need a valid state index. A run times out at 100 moves.
- Use 1–512 named states and 2–6 named actions. Each list needs unique names of 1–48 letters, numbers, spaces, underscores, dots or dashes. Avoid surrounding spaces. Files are limited to 1 MiB.
- Choose **Open JSON → Train agent → Export JavaScript**. The controller is a self-contained ES module. **Save agent** downloads a `forge-agent-1` JSON checkpoint instead, with the game, settings, completed count and action values. Keep checkpoints if you want to resume.
- Forge learns from the rules you supply. For an existing game, map game state to the same names and apply the returned move in your update loop. A game with hidden state, continuous inputs or randomness may need a simplified model. Game Lab does not read a running game window or execute uploaded scripts.

### Play the trained vault example

Save the exported `crystal-vault.mjs` beside the following `index.html`. Serve that folder locally with `python -m http.server 8000 --bind 127.0.0.1` and open [the local demo](http://127.0.0.1:8000/). Click **Agent move** to see the trained policy play through the game. You can also choose a move yourself.

```html
<!doctype html>
<meta charset="utf-8">
<title>Crystal vault</title>
<h1>Crystal vault</h1>
<p id="scene"></p>
<div id="moves"></div>
<button id="restart">Restart</button>
<script type="module">
  import { act, actions, game } from './crystal-vault.mjs';
  const scene = document.querySelector('#scene');
  const moves = document.querySelector('#moves');
  let state, score, count;
  function draw(end) {
    const name = game.states[state].name;
    scene.textContent = [name, score + ' points', end].join(' · ');
    moves.replaceChildren();
    if (end !== 'play') return;
    for (const label of ['Agent move', ...actions]) {
      const button = document.createElement('button');
      button.textContent = label;
      button.onclick = () => {
        const action = label === 'Agent move' ? act(name) : label;
        const [next, reward, result] = game.states[state].moves[actions.indexOf(action)];
        state = next;
        score += reward;
        count += 1;
        draw(count === 100 && result === 'play' ? 'timeout' : result);
      };
      moves.append(button);
    }
  }
  function start() { state = score = count = 0; draw('play'); }
  document.querySelector('#restart').onclick = start;
  start();
</script>
```

## Controller interface

The module exports `game`, `actions`, `act(observation)` and `knows(observation)`. An unknown observation falls back to the first action. You can use `knows` to supply your own fallback. Run the controller once per game decision.

| Game | Observation before a move | Score |
| --- | --- | --- |
| Custom | Exact case-sensitive state name | Sum of rewards |
| Course | Row-major tile number, top left is 0 | Sum of rewards |
| Sky Courier | [altitude, vertical speed, beacon altitude, moves to beacon] with ranges 0–16, −2–2, 4–12 and 1–5 | Beacons crossed out of 16 |
| Switchback | [car lane, next road center] with center 3–9 | Bends completed out of 80 |

For the full reset, motion and reward rules see [the game engine](../../src/games/world.ts). Run `npm test` for repeatable numerical tests or build Forge and run `npm run test:e2e -- tests/games.spec.ts` with Chromium installed. The fixed evaluation scenarios support comparisons. Try other seeds before relying on a policy in a new game. No score guarantees generalization.
