# Introduction
**Supervised learning** is a fundamental machine learning paradigm where models are trained on labeled datasets

# Linear Regression
**Linear regression** is a statistical and machine learning method used to model the relationship between a dependent variable (often called the response or outcome) and one or more independent variables
## How to use
To use this make sure you use the `linearRegression()` method
```js
Supervised.linearRegression(x,y);
/*
 * @returns
 * slope: number,
 * intercept: number,
 * predict: function(number): number,
 * draw: function(number, number, number): number,
 * coefficients: { slope: number, intercept: number },
 * rSquared: number,
 * residuals: number[],
 * standardError: number
 */
```
## Example
To use the method here is the code to use it
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
const x = [1, 2, 3], y = [2, 4, 5];
const result = ml.linearRegression(x, y);

console.log(`Line: ${result.equation}`);
console.log(`Prediction for x=4: ${result.predict(4)}`);
```

# Logistic Regression
**Logistic regression** is a fundamental statistical and machine learning technique used for binary classification tasks
## How to use
To use this make sure you use the `logisticRegression()` method
```js
Supervised.logisticRegression(x,y, options = {});
/*
 * @returns
 * weights: Number[],
 * bias: Number,
 * predict: function(array): Number,
 * predictProbability: function(array): Number,
 * classify: function(array): Number,
 * drawDecisionBoundary: function(minX, maxX, step): Array
 */
```
## Example
To use the method here is the code to use it
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Sample data: points in 2D with labels
const x = [
  [1.0, 2.0],
  [1.5, 1.8],
  [5.0, 8.0],
  [8.0, 8.0],
  [1.0, 0.6],
  [9.0, 11.0]
];
const y = [0, 0, 1, 1, 0, 1];
// Create the logistic regression model
const model = ml.logisticRegression(x, y, { learningRate: 0.1, iterations: 200 });
// Test the model with a new sample
const newSample = [2.0, 3.0];
const prediction = model.classify(newSample);
console.log("Classified as:", prediction);
```