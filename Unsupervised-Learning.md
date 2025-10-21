# Introduction
**Unsupervised learning** is a type of machine learning where algorithms analyze and identify patterns in unlabeled data.

# K-Means Clustering
**K-Means Clustering** groups similar data points together based on their features, uncovering hidden patterns in unlabeled data.

## How to use
```js
Unsupervised.KMeansClustering(data, k, options = {});
/*
 * @returns
 * centroids: Array.<Array.<number>>, 
 * assignments: Array.<number>, 
 * iterations: number, 
 * labels: Array|undefined
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| maxIterations | Number | `100` | Maximum number of iterations |
| tolerance | Number | `1e-4` | Convergence tolerance |
| allowLabels | boolean | `true` | Whether the first column contains labels |

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();
// Sample dataset: 2D points
const data = [
    [1.0, 2.0],
    [1.5, 1.8],
    [5.0, 8.0],
    [8.0, 8.0],
    [1.0, 0.6],
    [9.0, 11.0]
];
// Number of clusters
const k = 2;
// Call the KMeansClustering function
const result = ml.KMeansClustering(data, k);
console.log("Centroids:", result.centroids);
console.log("Assignments:", result.assignments);
console.log("Number of iterations:", result.iterations);
```