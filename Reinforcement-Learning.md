# Introduction
type of machine learning where an agent learns how to behave in an environment by performing actions and receiving rewards or penalties in return, aiming to maximize the cumulative reward over time

# QLearning
**Q-learning** is a reinforcement learning algorithm that trains an agent to assign values to its possible actions based on its current state, without requiring a model of the environment (model-free)

## How to use
To use this make sure you use the `QLearning()` method
```js
Reinforcement.QLearning(states, action, options={});
/*
 * @returns QLearning
 */
```
## Options
| name | type | default	| Description |
| ---- | ---- | ------- | ----------- |
| learningRate | Number | `0.1` | Changes the learning rate of the algorithm (alpha) |
| discountFactor | Number | `0.9` | Adds a discount factor to it (gamma) |
| epsilon | Number | `0.2` | exploration rate |


## Exmaple
```js
import { Reinforcement } from "./classes/machine_learning.class.js"; // facade that returns a QLearning agent
// The facade calls new QLearning(numStates, numActions, learningRate, discountFactor, epsilon).
// API we will use: chooseAction(state), updateQTable(state, action, reward, nextState), getQTable()
// (see extras/qlearning.js) 

// 1) Create agent (adjust hyper-parameters as you like)
const r = new Reinforcement();
const q = r.QLearning(5, 3, {
  learningRate: 0.008,     // alpha
  discountFactor: 0.10,  // gamma
  epsilon: 0.001           // exploration rate
});

// 2) Define a tiny deterministic environment
const NUM_STATES = 5;         // states 0..4 (4 is terminal)
const NUM_ACTIONS = 3;        // 0: right, 1: left, 2: stay
const TERMINAL_STATE = 4;

// Transition dynamics
function step(state, action) {
  let nextState = state;
  if (action === 0) nextState = Math.min(state + 1, NUM_STATES - 1); // right
  else if (action === 1) nextState = Math.max(state - 1, 0);         // left
  else if (action === 2) nextState = state;                           // stay

  // Reward: +10 only if we are in terminal; small penalty otherwise
  const reward = nextState === TERMINAL_STATE ? 10 : -1;
  const done = nextState === TERMINAL_STATE;
  return { nextState, reward, done };
}

// 3) Training loop (episodes)
const EPISODES = 200;
const MAX_STEPS = 50;

for (let ep = 1; ep <= EPISODES; ep++) {
  // Start from a random non-terminal state
  let state = Math.floor(Math.random() * (NUM_STATES - 1));
  let totalReward = 0;

  for (let t = 0; t < MAX_STEPS; t++) {
    // epsilon-greedy action
    const action = q.chooseAction(state);

    // environment step
    const { nextState, reward, done } = step(state, action);

    // Q update
    q.updateQTable(state, action, reward, nextState);

    totalReward += reward;
    state = nextState;
    if (done) break;
  }

  // Log some progress
  if (ep % 10 === 0) {
    console.log(
      `Episode ${ep}/${EPISODES} — totalReward=${totalReward.toFixed(2)}`
    );
  }
}

// 4) Inspect learned Q-table
const qTable = q.getQTable();
console.log("Learned Q-table:");
for (let s = 0; s < NUM_STATES; s++) {
  console.log(`State ${s}:`, qTable[s].map(v => Number(v.toFixed(3))));
}

// 5) Derive a greedy policy (best action per state)
function argMax(arr) {
  const max = Math.max(...arr);
  const idxs = arr
    .map((v, i) => ({ v, i }))
    .filter(el => el.v === max)
    .map(el => el.i);
  return idxs[Math.floor(Math.random() * idxs.length)];
}

console.log("Greedy policy (best action per state):");
for (let s = 0; s < NUM_STATES; s++) {
  const bestAction = argMax(qTable[s]);
  console.log(`π(${s}) = ${bestAction}  // 0:right, 1:left, 2:stay`);
}

```

# DQN
**Deep Q-Network (DQN)** is a reinforcement learning algorithm that combines Q-learning with deep neural networks to enable agents to learn optimal actions in complex environments

## How to use
```js
import { Reinforcement } from "./classes/machine_learning.class.js";
const r = new Reinforcement();
r.DQN();
/*
 * @returns DQNAgent
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| stateSize | Number | `undefined` | Size of state vector |
| actionSize | Number | `undefined` | Number of possible actions |
| hiddenSize | Number | `24` | Number of neurons in hidden layer |
| memoryCapacity | Number | `10000` | Replay memory capacity |
| batchSize | Number | `32` | Batch size for training |
| gamma | Number | `0.95` | Discount factor |
| epsilon | Number | `1.0` | Exploration rate |
| epsilonDecay | Number | `0.995` | Decay rate of epsilon |
| epsilonMin | Number | `0.01` | Minimum epsilon |
| learningRate | Number | `0.01` | Learning rate for training |

## Example
```js

import { Reinforcement } from "./classes/machine_learning.class.js";

// --- Tiny 1D environment for a quick DQN demo ---
class OneDimCenteringEnv {
    constructor() {
        this.reset();
    }
    reset() {
        // start at random position in [-1, 1]
        this.x = (Math.random() * 2) - 1;
        return this.state(); // [x]
    }
    state() {
        return [this.x];
    }
    step(action) {
        // action: 0=left, 1=right
        const stepSize = 0.05;
        if (action === 0) this.x -= stepSize;
        else this.x += stepSize;

        // clip position to [-1, 1]
        this.x = Math.max(-1, Math.min(1, this.x));

        // reward: +1 when near center, tiny penalty otherwise
        const done = Math.abs(this.x) <= 0.05;
        const reward = done ? 1.0 : -0.01;

        return {
        nextState: this.state(),
        reward,
        done
        };
    }
}
// --- Create DQN agent via Reinforcement.DQN ---
const R = new Reinforcement();

// Match DQNAgent config expected by extras/dqn.js
// stateSize = 1 (x), actionSize = 2 (left/right)
const agent = R.DQN({
    stateSize: 1,
    actionSize: 2,
    options: {
        hiddenSize: 24,
        memoryCapacity: 10000,
        batchSize: 32,
        gamma: 0.95,
        epsilon: 0.05,        // start exploring
        epsilonDecay: 0.997, // decay per replay()
        epsilonMin: 0.01,
        learningRate: 0.01
    }
});
const env = new OneDimCenteringEnv();
async function train(episodes = 50, maxSteps = 200) {
    for (let ep = 1; ep <= episodes; ep++) {
        let state = env.reset();     // [x]
        let totalReward = 0;

        for (let t = 0; t < maxSteps; t++) {
        // choose action via epsilon-greedy policy
        const action = agent.act(state);
        // environment transition
        const { nextState, reward, done } = env.step(action);
        // store experience
        agent.remember(state, action, reward, nextState, done);
        // train from replay memory
        agent.replay();
        // advance
        totalReward += reward;
        state = nextState;
        if (done) break;
        }
        console.log(`Episode ${ep} | totalReward=${totalReward.toFixed(3)} | epsilon=${agent.epsilon.toFixed(3)}`);
    }
    console.log("Training complete.");
    console.log("Last immediate reward:", agent.immediateReward());
    console.log("Accumulated reward score:", agent.rewardScore());
}
// Kick off training
train(50, 200).catch(console.error);
```

# SARSA
**State-Action-Reward-State-Action (SARSA)**, is an on-policy reinforcement learning algorithm used to learn optimal policies in environments modeled as Markov decision processes

## How to use
```js
import { Reinforcement } from "./classes/machine_learning.class";
const r = new Reinforcement();
r.SARSA();
/*
 * @reutrns SARSA
 */
```

## Options

| name | type | default | description |
| alpha | Number | `0.1` | Learning rate. |
| gamma | Number | `0.9` | Discount factor. |
| epsilon | Number | `0.1` | Exploration rate. |

## Example
```js

/**
 * Demo: Train SARSA on a 4x4 GridWorld using your ml.js setup.
 *
 * Grid:
 *  S . . .
 *  . # . .
 *  . . . .
 *  . . . G
 *
 * S = start (0,0)
 * G = goal  (3,3)
 * # = wall  (1,1) impassable
 * Reward: -1 per step, +10 at goal
 */

import { Reinforcement } from "./classes/machine_learning.class.js"; // uses Reinforcement.SARSA(...) factory
// Note: The SARSA class expects states[], actions[], and an env with reset() & step() methods. [2](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/machine_learning.class.js)

/** ---- Build a small GridWorld environment ---- */
class GridWorld {
    constructor(width = 4, height = 4) {
        this.w = width;
        this.h = height;
        this.start = { x: 0, y: 0 };
        this.goal = { x: 3, y: 3 };
        this.walls = new Set(["1,1"]); // (x=1,y=1) is blocked
        this.state = this._toState(this.start.x, this.start.y);
    }

    /** map (x,y) -> state string "x,y" (matches SARSA Q-table key usage) */
    _toState(x, y) {
        return `${x},${y}`;
    }

    /** reset() returns initial state string */
    reset() {
        this.state = this._toState(this.start.x, this.start.y);
        return this.state;
    }

    /**
     * step(state, action) -> { nextState, reward, done }
     * Allowed actions: 'UP','DOWN','LEFT','RIGHT'
     */
    step(state, action) {
        const [sx, sy] = state.split(",").map(Number);
        let nx = sx, ny = sy;

        switch (action) {
        case "UP":    ny = Math.max(0, sy - 1); break;
        case "DOWN":  ny = Math.min(this.h - 1, sy + 1); break;
        case "LEFT":  nx = Math.max(0, sx - 1); break;
        case "RIGHT": nx = Math.min(this.w - 1, sx + 1); break;
        default: break;
        }

        const blocked = this.walls.has(`${nx},${ny}`);
        if (blocked) { // bump into wall: stay put, small penalty
        nx = sx; ny = sy;
        }

        const nextState = this._toState(nx, ny);
        const atGoal = (nx === this.goal.x && ny === this.goal.y);

        // reward shaping
        const reward = atGoal ? 10 : (blocked ? -2 : -1);
        const done = atGoal;

        this.state = nextState;
        return { nextState, reward, done };
    }
}

/** ---- Define state & action spaces for SARSA ---- */
const WIDTH = 4, HEIGHT = 4;
const states = [];
for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
        states.push(`${x},${y}`);
    }
}
const actions = ["UP", "DOWN", "LEFT", "RIGHT"];

/** ---- Create SARSA agent via your factory ---- */
// Reinforcement.SARSA(states, actions, { alpha, gamma, epsilon }) returns an agent with .chooseAction, .update, .runEpisode, and Q table. [2](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/machine_learning.class.js)[1](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/sarsa.js)
const r = new Reinforcement();
const agent = r.SARSA(states, actions, {
  alpha: 0.2,   // learning rate
  gamma: 0.95,  // discount factor
  epsilon: 0.2  // exploration rate
});

/** ---- Train for multiple episodes ---- */
const env = new GridWorld(WIDTH, HEIGHT);
const EPISODES = 200;

for (let ep = 1; ep <= EPISODES; ep++) {
    agent.runEpisode(env, /*maxSteps*/ 200); // internally: reset->chooseAction->step->update loop (on-policy) [1](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/sarsa.js)
    // Optional: simple annealing of epsilon
    if (ep % 50 === 0) {
        agent.epsilon = Math.max(0.05, agent.epsilon * 0.9);
        console.log(`Episode ${ep} done. epsilon=${agent.epsilon.toFixed(3)}`);
    }
}

/** ---- Inspect learned policy & Q-values ---- */
function bestActionFor(state) {
    const q = agent.Q[state];
    if (!q) return null;
    // choose the action with max Q(s,a); break ties randomly (same logic as chooseAction exploit path) [1](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/sarsa.js)
    let maxQ = -Infinity;
    let best = [];
    for (const a of actions) {
        const val = q[a];
        if (val > maxQ) { maxQ = val; best = [a]; }
        else if (val === maxQ) { best.push(a); }
    }
    return best.length ? best[Math.floor(Math.random() * best.length)] : null;
}

// Print a small policy grid (arrows) and a few Q-values
console.log("\nLearned policy (best action per state):");
for (let y = 0; y < HEIGHT; y++) {
    let row = "";
    for (let x = 0; x < WIDTH; x++) {
        const s = `${x},${y}`;
        let symbol = "•";
        if (s === `${env.goal.x},${env.goal.y}`) symbol = "G";
        else if (s === `${env.start.x},${env.start.y}`) symbol = "S";
        else if (env.walls.has(s)) symbol = "#";
        else {
        const a = bestActionFor(s);
        symbol =
            a === "UP" ? "↑" :
            a === "DOWN" ? "↓" :
            a === "LEFT" ? "←" :
            a === "RIGHT" ? "→" : "•";
        }
        row += ` ${symbol} `;
    }
    console.log(row);
}

console.log("\nSample Q-values around start:");
console.table({
    "0,0": agent.Q["0,0"],
    "0,1": agent.Q["0,1"],
    "1,0": agent.Q["1,0"],
    "1,1 (wall)": agent.Q["1,1"]
});
```

# PGM

**Policy Gradient agent (PGMs)** approach that directly optimizes a policy to maximize expected cumulative rewards. 

## How to use
```js
import { Reinforcement } from "./classes/machine_learning.class.js";
const r = new Reinforcement();
r.PGM()
```

## Example
```js
import { Reinforcement } from "./classes/machine_learning.class.js";
import { MLMath } from "./classes/mlmath.class.js";
// --- Simple environment: 2-armed bandit ------------------------------------
// Each step: you provide a "state" vector and the bandit rewards.
// We'll use a fixed 2-D state for illustration. Arm 0 pays ~0.2, Arm 1 pays ~0.8.
class TwoArmedBandit {
    constructor() {
        this.actionSize = 2;
        // Fixed state (you can randomize or parameterize if you want)
        this.state = [1.0, 0.0]; // Example 2-D state vector
    }

    reset() {
        // For bandits, an "episode" can be a single decision; keep it trivial.
        return [...this.state];
    }

    step(action) {
        // Stochastic rewards: arm 0 -> Bernoulli(0.2), arm 1 -> Bernoulli(0.8)
        const p = action === 0 ? 0.2 : 0.8;
        const reward = Math.random() < p ? 1 : 0;

        // Bandit episodes end immediately after one action
        const done = true;
        const nextState = [...this.state];
        return { nextState, reward, done };
    }
    }

    // --- PMG Demo ----------------------------------------------------------------

    (async function runPGMDemo() {
    const env = new TwoArmedBandit();

    // Your library exposes PGM via Reinforcement.PGM(stateSize, actionSize, learningRate)
    // PolicyGradient in pgm.js expects (stateSize, actionSize, learningRate = 0.01)
    // We'll use stateSize=2, actionSize=2, learningRate=0.05 for faster demo convergence.
    const r = new Reinforcement(); // [3](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/machine_learning.class.js)
    const stateSize = 2;
    const actionSize = env.actionSize;
    const learningRate = 0.05;

    const agent = r.PGM(stateSize, actionSize, learningRate); // [3](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/machine_learning.class.js)

    // Training parameters
    const episodes = 200;              // Number of episodes to play
    const printEvery = 20;             // Log progress cadence
    const baselineReward = 0;          // No baseline; rewards are normalized in agent.update()

    // Stats
    let movingAvg = 0;
    const alphaMA = 0.05;              // Moving average smoothing

    for (let ep = 1; ep <= episodes; ep++) {
        const episodeStates = [];
        const episodeActions = [];
        const episodeRewards = [];

        // Bandit: one decision per episode
        let state = env.reset();         // e.g., [1.0, 0.0]

        // Select action using current policy
        const action = agent.selectAction(state); // from pgm.js [2](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/pgm.js)

        // Step the environment
        const { nextState, reward, done } = env.step(action);

        // Collect trajectory (single timestep here)
        episodeStates.push(state);
        episodeActions.push(action);
        episodeRewards.push(reward - baselineReward);

        // Update policy with the episode roll-out
        agent.update(episodeStates, episodeActions, episodeRewards); // from pgm.js [2](https://ashlanduniversity-my.sharepoint.com/personal/gzeager_ashland_edu/Documents/Microsoft%20Copilot%20Chat%20Files/pgm.js)

        // Track moving average of rewards
        movingAvg = (1 - alphaMA) * movingAvg + alphaMA * reward;

        if (ep % printEvery === 0) {
        // Quick peek at the policy: softmax over current linear scores for the fixed state
        const scores = agent.weights.map((row) =>
            row.reduce((sum, w, j) => sum + w * state[j], 0)
        );
        const probs = MLMath.Softmax(scores);
        console.log(
            `Episode ${ep}: reward=${reward.toFixed(2)} | movingAvg=${movingAvg.toFixed(3)} | π(a|s)=[${probs.map(p => p.toFixed(3)).join(", ")}]`
        );
        }

        if (!done) {
        state = nextState;
        }
    }

    console.log("Training complete.");
})();
```


# DDPG
**Deep Deterministic Policy Gradient (DDPG)** is a reinforcement learning algorithm designed for environments with continuous action spaces

## How to use
```js
import { Reinforcement } from "./classes/machine_learning.class.js";
const r = new Reinforcement();
r.DDPG()
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| gamma | Number | `0.99` | Discount factor for future rewards. |
| actorLearningRate | Number | `0.001` | Learning rate for the actor network. |
| criticLearningRate | Number | `0.002` | Learning rate for the critic network. |
| memoryCapacity | Number | `10000` | Capacity of the experience replay buffer. |
| batchSize | Number | `64` | Batch size for training. |

## Example
```js

```