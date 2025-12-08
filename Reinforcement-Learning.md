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

# PGM

# DDPG
