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