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
| learningRate | Number | 0.1 | Changes the learning rate of the algorithm (alpha) |
| discountFactor | Number | 0.9 | Adds a discount factor to it (gamma) |
| epsilon | Number | 0.2 | exploration rate |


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

# SARSA

# PGM

# DDPG
