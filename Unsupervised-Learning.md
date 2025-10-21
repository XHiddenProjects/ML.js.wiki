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


