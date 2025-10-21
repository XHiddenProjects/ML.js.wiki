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

***

# Hierarchical Clustering
**Hierarchical Clustering** is an unsupervised machine learning technique that builds a hierarchy of clusters.

## How to use
```js
Unsupervised.HierarchicalClustering(data, options = {});
/*
 * @returns
 * clusters: Array.<Array.<{index:number, point:Array<number>, label: any}>>,
 * clusterIndices: Array.<Array.<number>>,
 * linkage: string,
 * metric: string,
 * nClusters: number
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| linkage | 'single'\|'complete'\|'average' | `single` | Linkage criterion. |
| metric | 'euclidean'\|'manhattan' | `euclidean` | Distance metric. |
| nClusters | Number | `2` | Desired number of clusters. |
| allowLabels | Boolean | `false` | If true, treat first column as label and ignore in clustering. |

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();
// Example data: 2D points with optional labels
const data = [
  ['A', 1.0, 2.0],
  ['B', 1.5, 1.8],
  ['C', 5.0, 8.0],
  ['D', 8.0, 8.0],
  ['E', 1.0, 0.6],
  ['F', 9.0, 11.0]
];
// Options: clustering into 2 clusters using complete linkage
const options = {
  nClusters: 2,
  linkage: 'complete',
  metric: 'euclidean',
  allowLabels: true
};
// Perform hierarchical clustering
const result = ml.HierarchicalClustering(data, options);
// Output the clustering result
console.log('Clusters:', result.clusters);
console.log('Cluster Indices:', result.clusterIndices);
console.log('Linkage:', result.linkage);
console.log('Metric:', result.metric);
console.log('Number of Clusters:', result.nClusters);
```

***

# PCA
**Principal Component Analysis (PCA)** is a statistical technique used to reduce the dimensionality of large datasets by transforming a set of potentially correlated variables into a smaller set of uncorrelated variables called principal components.

## How to use
```js
Unsupervised.PCA(data, options = {});
/*
 * @returns
 * components: Array.<Array.<number>>,      // principal axes (nComponents x nFeatures)
 * explainedVariance: Array.<number>,       // variance explained by each component
 * mean: Array.<number>,                    // per-feature mean used for centering
 * transform: function(Array.<Array.<number>>): Array.<Array.<number>>,
 * inverseTransform: function(Array.<Array.<number>>): Array.<Array.<number>>,
 * project: function(Array.<number>): Array.<number>,
 * explainedVarianceRatio: Array.<number>
 */
```

## Options
|name|type|default|description|
| -- | -- | ----- | --------- |
| nComponents | Number\|null | `null` | Number of principal components to keep |
| maxIter | Number | `1000` | Max iterations for power method |
| tol | Number | `1e-9` | Tolerance for power method convergence |

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();
// Generate synthetic data: 100 samples around a line
const data = [];
for (let i = 0; i < 100; i++) {
    const x = Math.random() * 10;
    const y = 2 * x + Math.random() * 2; // linear relation with noise
    data.push([x, y]);
}
// Perform PCA to reduce to 1 component
const pcaResult = ml.PCA(data, { nComponents: 1 });
// Project data onto the principal component
const projectedData = data.map(sample => pcaResult.project(sample));
// Log the results
console.log("Original Data (first 5 samples):", data.slice(0, 5));
console.log("Projected Data (first 5 samples):", projectedData.slice(0, 5));
console.log("Principal Components:", pcaResult.components);
console.log("Explained Variance Ratio:", pcaResult.explainedVarianceRatio);
```

***

# ICA
**Independent Component Analysis (ICA)** is a computational method used to separate a multivariate signal into additive, independent components by identifying hidden factors or signals from observed data.

## How to use
```js
Unsupervised.ICA(data, options = {});
/*
 * components: Array.<Array.<number>>,      // independent components (nComponents x nFeatures)
 * transform: function(Array.<Array.<number>>): Array.<Array.<number>>,
 * inverseTransform: function(Array.<Array.<number>>): Array.<Array.<number>>,
 * project: function(Array.<number>): Array.<number>
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| nComponents | Number | `nFeatures` | Number of independent components to extract |
| maxIter | Number | `200` | Maximum number of iterations |
| tol | Number | `1e-4` | Tolerance for convergence |

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();
// Sample data: 2 signals mixed together
const data = [
  [1.0, 2.0],
  [1.5, 1.8],
  [2.0, 1.0],
  [2.5, 1.2],
  [3.0, 0.8],
  [3.5, 0.5],
  [4.0, 0.2],
  [4.5, -0.2],
  [5.0, -0.5],
  [5.5, -0.8]
];
// Run ICA to extract 2 independent components
const icaResult = ml.ICA(data, { nComponents: 2, maxIter: 500, tol: 1e-5 });
// Access the independent components
console.log("Components (W):", icaResult.components);
// Transform the data to the independent component space
const transformedData = icaResult.transform(data);
console.log("Transformed Data (Independent Components):", transformedData);
// Project a new sample
console.log(icaResult);
const newSample = [3.0, 0.0];
const projectedSample = icaResult.project(newSample);
console.log("Projection of new sample:", projectedSample);
```

***

# t-SNE
**t-Distributed Stochastic Neighbor Embedding** is a non-linear dimensionality reduction technique primarily used for visualizing high-dimensional data in a lower-dimensional space, typically two or three dimensions

## How to use
```js
Unsupervised.tSNE(data, options = {});
/*
 * @returns
 * Number[][]
 */
```

## Options
| name | type | default | description |
| ---- | ---- | ------- | ----------- |
| perplexity | Number | `30` | Controls the balance between local and global aspects of the data |
| dim | Number | `2` | Specifies the number of dimensions for the output embedding. |
| maxIter | Number | `1000` | The maximum number of iterations for the optimization process. | 
| learningRate | Number | `200` | Determines the step size during the gradient descent optimization. | 

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();
// Generate sample high-dimensional data
const data = [];
for (let i = 0; i < 100; i++)
    // Create random points in 10D space
    data.push(Array.from({ length: 10 }, () => Math.random()));
// Run t-SNE
const embeddedPoints = ml.tSNE(data, {
    perplexity: 30,
    dim: 2,
    maxIter: 1000,
    learningRate: 200
});
// Log the low-dimensional embedding
console.log(embeddedPoints);
```

***

# DBSCAN
**Density-Based Spatial Clustering of Applications with Noise (DBSCAN)** is a powerful, density-based clustering algorithm that groups together points that are closely packed while marking outliers as noise.

## How to use
```js
Unsupervised.DScan(eps, minPts, points);
/*
 * @returns
 * Number[]
 */
```

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();

// Sample data points
const dataPoints = [
    [1.0, 2.0],
    [1.5, 1.8],
    [5.0, 8.0],
    [8.0, 8.0],
    [1.2, 0.8],
    [9.0, 11.0],
    [8.5, 9.0],
    [0.5, 1.0]
];
// Create a DBScan instance with eps=2.0 and minPts=2
const dbscan = ml.DBScan(2.0, 2, dataPoints);
// Output the results
console.log("Data Points:", dataPoints);
console.log("Cluster Labels:", dbscan);
```

***

# TSD
**Time series decomposition** is a statistical technique that breaks down a time series into distinct components to better understand its underlying patterns.

## How to use
```js
Unsupervised.DecomposeTimeSeries(data, seasonalPeriod = 12);
/*
 * @returns
 * trend: Number[]
 * seasonal: Number[]
 * residual: Number[]
 */
```

## Example
```js
import { Unsupervised } from './classes/machine_learning.class.js';
const ml = new Unsupervised();
// Sample time series data (e.g., monthly sales over 24 months)
const sampleData = [120, 130, 125, 140, 135, 150, 155, 160, 165, 170, 175, 180,
                    125, 135, 130, 145, 140, 155, 160, 165, 170, 175, 180, 185];
// Call the decomposition function
const result = ml.DecomposeTimeSeries(sampleData, 12);
// Log the results
console.log("Trend component:", result.trend);
console.log("Seasonal component:", result.seasonal);
console.log("Residual component:", result.residual);
```