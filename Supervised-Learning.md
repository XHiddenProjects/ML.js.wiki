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
// Sample data points
const xData = [1, 2, 3, 4, 5];
const yData = [2, 4, 5, 4, 5];

// Call the linearRegression function
const regressionResult = ml.linearRegression(xData, yData);

// Output the regression details
console.log("Slope:", regressionResult.slope);
console.log("Intercept:", regressionResult.intercept);
console.log("Regression Equation:", regressionResult.equation);
console.log("R-squared:", regressionResult.rSquared);
console.log("Standard Error:", regressionResult.standardError);
console.log("Residuals:", regressionResult.residuals);

// Make a prediction for a new x value
const newX = 6;
const predictedY = regressionResult.predict(newX);
console.log(`Prediction for x=${newX}: y=${predictedY}`);

// Generate points for the regression line between x=0 and x=6
const linePoints = regressionResult.draw(0, 6, 1);
console.log("Line points for plotting:", linePoints);
```