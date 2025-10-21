# Introduction
**Supervised learning** is a fundamental machine learning paradigm where models are trained on labeled datasets

# Linear Regression
**Linear regression** is a statistical and machine learning method used to model the relationship between a dependent variable (often called the response or outcome) and one or more independent variables
## How to use
To use this make sure you use the `LinearRegression()` method
```js
Supervised.LinearRegression(x,y);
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
const result = ml.LinearRegression(x, y);

console.log(`Line: ${result.equation}`);
console.log(`Prediction for x=4: ${result.predict(4)}`);
```

***

# Logistic Regression
**Logistic regression** is a fundamental statistical and machine learning technique used for binary classification tasks
## How to use
To use this make sure you use the `LogisticRegression()` method
```js
Supervised.LogisticRegression(x,y, options = {});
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

## Options
| name | type | default | Description |
| ---- | ---- | ------- | ----- |
| learningRate | Number | `0.001` | Changes the learning rate |
| iterations | Number   | `1000` | Changes the iterations being learned |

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
const model = ml.LogisticRegression(x, y, { learningRate: 0.1, iterations: 200 });
// Test the model with a new sample
const newSample = [2.0, 3.0];
const prediction = model.classify(newSample);
console.log("Classified as:", prediction);
```
***
# Decision Tree
A **decision tree** is a supervised machine learning algorithm used for both classification and regression tasks.
## How to use
To use this make sure you use the `DecisionTree()` method
```js
Supervised.DecisionTree(data, features = [], options = {});
/*
 * @returns
 * predict: (arg0: number[]) => any;
 * tree: {
        featureIndex: number;
        featureName: string;
        featureValue: number;
        left: {
            class: string;
            type: string;
        };
        right: {
            class: string;
            type: string;
        };
        type: string;
    };
 * features: any[];
 */
```

## Options
| name | type | default | Description |
| ---- | ---- | ------- | ----- |
| maxDepth | Number | `10` |  Max depth of the tree  |
| minSamplesSplit | Number | `2` | Minimum samples to split | 


## Example
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Sample dataset: [feature1, feature2, label]
const data = [
  [5.1, 3.5, 'Setosa'],
  [4.9, 3.0, 'Setosa'],
  [6.2, 3.4, 'Versicolor'],
  [5.9, 3.0, 'Versicolor'],
  [6.9, 3.1, 'Virginica'],
  [5.5, 2.3, 'Virginica']
];
// Features names
const features = ['sepal length', 'sepal width'];
// Create the decision tree classifier
const model = ml.DecisionTree(data, features, {maxDepth: 3, minSamplesSplit: 2});
// Sample to predict
const sample = [5.7, 3.0];
// Make prediction
const predictedClass = model.predict(sample);
console.log("Predicted class:", predictedClass);
```

***

# Random Forest
**Random forest** is an ensemble learning method used for classification, regression.
## How to use
```js
Supervised.RandomForest(data, features = [], options = {});
/*
 * @returns
 * predict: function(sample): any,
 * trees: Array,
 * nEstimators: number,
 * featureSubsetSize: number
 */
```
## Options
| name | type | default | Description |
| ---- | ---- | ------- | ----- |
| nEstimators | Number  | `10` | Number of estimators |
| maxDepth    | Number | `10`  | Maximum depth of the tree |
| minSamplesSplit | Number | `2` | Minimum samples to split |
| maxFeatures | Number | `features.length|1` | Maximum features to use | 

## Example
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Sample dataset: [feature1, feature2, label]
// Sample dataset: each data point is an array where last element is the label
const data = [
  [5.1, 3.5, 1.4, 0.2, 'setosa'],
  [4.9, 3.0, 1.4, 0.2, 'setosa'],
  [6.2, 3.4, 5.4, 2.3, 'virginica'],
  [5.9, 3.0, 5.1, 1.8, 'virginica'],
  [5.5, 2.3, 4.0, 1.3, 'versicolor'],
  [6.5, 2.8, 4.6, 1.5, 'versicolor']
];

// Define feature names
const features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'];

// Instantiate the Random Forest classifier
const rf = ml.RandomForests(data, features, {
  nEstimators: 20,
  maxDepth: 5,
  minSamplesSplit: 2,
  maxFeatures: 2
});

// Example new samples to classify
const newSamples = [
  [5.0, 3.6, 1.4, 0.2], // Likely 'setosa'
  [6.3, 3.3, 6.0, 2.5], // Likely 'virginica'
  [5.7, 2.8, 4.1, 1.3]  // Likely 'versicolor'
];

// Make predictions
newSamples.forEach((sample, index) => {
  const predictedClass = rf.predict(sample);
  console.log(`Sample ${index + 1}: ${sample} => Predicted class: ${predictedClass}`);
});
```

***

# Support Vector Machines (SVM)
**Support Vector Machines (SVMs)** are a set of supervised learning methods used for classification, regression, and outlier detection.

## How to use
```js
Supervised.SVM(features, labels, options = {});
/*
 * @returns
 * SVM
 */
```
## Options
| name | type | default | Description |
| ---- | ---- | ------- | ----- |
| cost | Number | `1`     |  The penalty parameter that controls the trade-off between achieving a low error and maintaining a smooth decision boundary.   |
| tol  | Number | `1e-4`  |  The tolerance for stopping criteria during optimization, determining how precise the solution needs to be.   |
| maxPasses | Number | `10` |  The maximum number of passes over the data to perform during training without any changes before stopping. |
| maxIterations | Number | `10000` | The maximum number of iterations allowed during the optimization process.  |
| kernal | String | `linear` |     The type of kernel function used to transform data, options include 'linear', 'poly', 'rbf', or 'sigmoid'.    |
| alphaTol | Number | `1e-6` | The tolerance for alpha values, determining the precision required when updating support vectors. |
| random | Number | `Math.random()` | A function for generating randomness, used for stochastic processes within the training. |
| kernalOptions | Object | `{degree: Number, gamma: Number, coef0: Number}` | Additional specific options for the chosen kernel, like degree for polynomial or gamma for RBF. |
| positiveClass | Number | `1`  | The label representing the positive class in binary classification tasks. |

## Example
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Sample training data: features and labels
const features = [
  [1.0, 2.0],
  [2.0, 3.0],
  [3.0, 3.0],
  [2.0, 1.0],
  [3.0, 2.0],
];
const labels = [1, 1, 1, -1, -1];
// Configuration options for the SVM
const options = {
  cost: 1.0,
  tol: 0.001,
  maxPasses: 10,
  maxIterations: 1000,
  kernel: 'rbf',
  kernelOptions: {
    gamma: 0.5
  },
  positiveClass: 1
};
// Creating and training the SVM
const svmModel = ml.SVM(features, labels, options);
// Now you can use svmModel to predict new data
const testFeatures = [
  [2.5, 2.5],
  [1.5, 1.0],
];
const predictions = testFeatures.map(f => svmModel.predict(f));
console.log('Predictions:', predictions);
```

***

# K-nearest neighbors (KNN)
**K-nearest neighbors (KNN)** algorithm is a non-parametric, supervised learning method used for both classification and regression tasks.

## How to use
```js
Supervised.KNN(trainingData, testPoint, k);
/*
 * @returns
 * predictedLabel: String, 
 * distance: Number, 
 * neighborCount: Number
 */
```

## Example
```js
// Sample training data
const trainingData = [
    { features: [1.0, 2.0], label: 'A' },
    { features: [1.5, 1.8], label: 'A' },
    { features: [5.0, 8.0], label: 'B' },
    { features: [8.0, 8.0], label: 'B' },
    { features: [1.0, 0.6], label: 'A' },
    { features: [9.0, 11.0], label: 'B' }
];
// Test point to classify
const testPoint = [2.0, 3.0];
// Number of neighbors to consider
const k = 3;
// Call the KNN function
const result = KNN(trainingData, testPoint, k);
console.log(`Predicted Label: ${result.predictedLabel}`);
console.log(`Distance to neighbors: ${result.distance}`);
console.log(`Number of neighbors with this label: ${result.neighborCount}`);
```

***

# Neural Network
**Neural network** is a computational model inspired by the structure and function of biological neural networks in the brain.

## How to use
```js
Supervised.NeuralNetwork(data, features, options);
/*
 * @returns
 * NeuralNetwork
 */
```

## Options
| name                  | type                                                 | default                | Description                                              |
|-----------------------|------------------------------------------------------|------------------------|----------------------------------------------------|
| hiddenLayers          | number                                               | `1`                     | Number of hidden layers                            |
| epoch                 | number                                               | `1000`                   | Number of training epochs                          |
| learningRate          | number                                               | `0.1`                    | Learning rate                                       |
| activation            | 'ReLU' \|'Tanh' \|'Sigmoid' \|'Linear'             | `Sigmoid`              | Activation function                                |
| regularization        | 'none' \|'L1' \|'L2'                                | `none`                 | Regularization type                                |
| regularizationRate    | number                                               | `0.01`                   | Regularization rate                                |
| noise                 | number                                               | `0`                      | Noise level to add to inputs                        |
| batch                 | number                                               | `15`                     | Batch size for training                             |
| ratioTrainTest        | number                                               | `0.8`                    | Train-test split ratio                              |
| type                  | 'classification' \|'regression'                     | `regression`           | Output type                                         |
| debug                 | boolean                                              | `false`                  | Debug in console      
| ones                  | boolean                                              | `false`                  | Sets the biases to 1's instead of 0's
                              


## Example
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Sample dataset: Iris-like data (sepal length, sepal width, petal length, petal width, species)
const data = [
  { sepalLength: 5.1, sepalWidth: 3.5, petalLength: 1.4, petalWidth: 0.2, label: 'setosa' },
  { sepalLength: 7.0, sepalWidth: 3.2, petalLength: 4.7, petalWidth: 1.4, label: 'versicolor' },
  { sepalLength: 6.3, sepalWidth: 3.3, petalLength: 6.0, petalWidth: 2.5, label: 'virginica' },
  // Add more samples...
];
// Features to be used
const features = ['sepalLength', 'sepalWidth', 'petalLength', 'petalWidth'];
// Initialize the neural network
const nn =  ml.NeuralNetwork(data, features, {
  hiddenLayers: [10, 10], // Two hidden layers with 10 neurons each
  epoch: 100,
  learningRate: 0.0001,
  activation: 'ReLU',
  type: 'classification',
  ratioTrainTest: 0.3,
  debug: false,
});
// Test prediction
const testSample = { sepalLength: 5.0, sepalWidth: 3.3, petalLength: 1.0, petalWidth: 0.2 };
const predictedLabel = nn.predict(testSample);
console.log('Predicted species:', predictedLabel);
// Evaluate accuracy on test data
const evaluation = nn.evaluate();
console.log('Model accuracy:', evaluation.accuracy);
```


***


# Gradient Boosting Machine (GBM)
**Gradient Boosting Machine (GBM)** is a forward learning ensemble method that sequentially builds regression or classification trees to create a strong predictive model from multiple weak learners, typically decision trees.

## How to use
```js
Supervised.GBM(data, features = [], options = {});
/*
 * @returns
 * predictedLabel: String, 
 * distance: Number, 
 * neighborCount: Number,
 * predict: (sample: any) => number,
 * predictAll(samples: any): any,
 * initialPrediction: number,
 * stumps: {},
 * nEstimators: any,
 * learningRate: any,
 * features: {};)
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| nEstimators | Number | `100` |The number of trees in the ensemble model. More trees can improve performance but increase computational cost.|
| learningRate | Number | `0.1` | The step size at each iteration while moving toward a minimum of the loss function. Smaller values make the model more robust but require more trees.|
| maxDepth | Number | `1` | The maximum depth of each tree. Limits how complex each tree can grow, helping to prevent overfitting. |
| minSamplesSplit | Number | `2` | The minimum number of samples required to split an internal node. Higher values prevent the model from creating nodes that split on very small sample sizes. |
| minSamplesLeaf | Number | `1` | The minimum number of samples required to be at a leaf node. Ensures leaves have enough samples to be meaningful. |
| subsample | Number | `1.0` | The fraction of samples to be used for fitting the individual base learners. Used in methods like stochastic gradient boosting to introduce randomness. |
| max_features | Number | `nFeatures` | he number of features to consider when looking for the best split at each node. Controls the randomness and diversity of the trees. |

## Example
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Synthetic dataset: y = 2 * x + noise
const data = [];
for (let i = 0; i < 100; i++) {
    const x = Math.random() * 10;
    const y = 2 * x + (Math.random() - 0.5);
    data.push([x, y]);
}

// Train GBM model
const gbm = ml.GBM(data, ['x'], {
    nEstimators: 50,
    learningRate: 0.1,
    maxDepth: 1,
    minSampleSplit: 2,
    minSamplesLeaf: 1,
    subsample: 0.8,
    max_features: 1
});

// Make predictions
const testSamples = [0, 2, 4, 6, 8, 10].map(x => [x]);
const predictions = gbm.predictAll(testSamples);

console.log("Test inputs:", testSamples);
console.log("Predictions:", predictions);
```

***

## AdaBoost
**Adaptive Boosting (AdaBoost)** is an ensemble machine learning algorithm that combines multiple weak learners—typically decision stumps—into a strong predictive model.

## How to use
```js
Supervised.AdaBoost(data, options = {});
/*
 * @returns
 * predict: function(Array<number>): number,
 * predictScore: function(Array<number>): number,
 * predictProbability: function(Array<number>): number,
 * stumps: Array,
 * alphas: Array,
 * nEstimators: number
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| nEstimators | Number | `50` | number of weak learners (typically decision trees) that the algorithm combines to form the final strong classifier. |

## Example
```js
import { Supervised } from './classes/machine_learning.class.js';
const ml = new Supervised();
// Sample dataset: [features..., label]
const data = [
  [1.0, 2.0, 0],  // features: [1.0, 2.0], label: 0
  [1.5, 1.8, 0],
  [5.0, 8.0, 1],
  [8.0, 8.0, 1],
  [1.0, 0.6, 0],
  [9.0, 11.0, 1]
];

// Create AdaBoost model with 10 estimators
const model = ml.AdaBoost(data, { nEstimators: 10 });

// Predict a new sample
const sample = [2.0, 3.0];
const prediction = model.predict(sample);
const probability = model.predictProbability(sample);
const score = model.predictScore(sample);

console.log("Prediction (0/1):", prediction);
console.log("Prediction Probability:", probability);
console.log("Prediction Score:", score);
```