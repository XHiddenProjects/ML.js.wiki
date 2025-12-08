# Introduction
**Artificial intelligence (AI)** is the capability of computational systems to perform tasks typically associated with human intelligence

# Natural Language Processing (NLP)
**Natural Language Processing (NLP)** is a subfield of artificial intelligence (AI) that enables computers to understand, interpret, and generate human language.

## Setting up
To set up the NLP you have to import it from _./classes/artificial_intelligence.class.js_
```js
import { NLP } from "./classes/artificial_intelligence.class.js";
// Instantiate the NLP class
const nlp = new NLP();
```

***

## Adding dictionary/train

```js
// Create a language dictionary (this is required)
nlp.addLanguage("en");

// Add some documents with intents in default language (e.g., English)
nlp.addDocument("Hello, how are you?", "greeting");
nlp.addDocument("Hi there!", "greeting");
nlp.addDocument("Goodbye!", "farewell");
nlp.addDocument("See you later.", "farewell");
...
// Add answers for each intent
nlp.addAnswer("greeting", "Hello! How can I help you?");
nlp.addAnswer("greeting", "Hi! What can I do for you?");
nlp.addAnswer("farewell", "Goodbye! Have a nice day.");
nlp.addAnswer("farewell", "See you later!");
...
``` 
After all that type
```js
nlp.train();
```
to train your model


***

## Inputting/Outputting response
To input and output the response, you will have to use the `process()` method

```js
//Input
const input = "Hi, what's up?";
const results = nlp.process(input);
//Output
const randomResponse = Math.floor(Math.random() * result.answers.length);
console.log(result.answers[randomResponse]);
```

***

## Importing/Exporting Model
You can import and export model in JSON format

To export model, use the `toJSON()` method
```js
// Serialize the model to JSON
const jsonModel = nlp.toJSON();
console.log("Serialized model:", jsonModel);
```

To import model, use the `fromJSON()` method
```js
// Optionally, load the model from JSON
const loadedNLP = NLP.fromJSON(jsonModel);
const newResult = loadedNLP.process("Bye now!");
```


***


## Full demo code
```js
import { NLP } from "./classes/artificial_intelligence.class.js";
// Instantiate the NLP class
const nlp = new NLP();
nlp.addLanguage("en");
// Add some documents with intents in default language (e.g., English)
nlp.addDocument("Hello, how are you?", "greeting");
nlp.addDocument("Hi there!", "greeting");
nlp.addDocument("Goodbye!", "farewell");
nlp.addDocument("See you later.", "farewell");
// Add answers for each intent
nlp.addAnswer("greeting", "Hello! How can I help you?");
nlp.addAnswer("greeting", "Hi! What can I do for you?");
nlp.addAnswer("farewell", "Goodbye! Have a nice day.");
nlp.addAnswer("farewell", "See you later!");
// Train the model
nlp.train();
// Classify a new user input
const result = nlp.process("Hi, what's up?");
console.log(`Intent: ${result.intent.name}, Score: ${result.intent.score}`);
console.log("Answers:", result.answers);

// Get all answers for an intent
const greetingAnswers = nlp.getAnswers("greeting");
console.log("Greeting answers:", greetingAnswers);

// Serialize the model to JSON
const jsonModel = nlp.toJSON();
console.log("Serialized model:", jsonModel);

// Optionally, load the model from JSON
const loadedNLP = NLP.fromJSON(jsonModel);
const newResult = loadedNLP.process("Bye now!");
console.log(`Loaded model - Intent: ${newResult.intent.name}, Score: ${newResult.intent.score}`);
```

# PixelDetection
**PixelDetection** is an AI that can compare 2 images or videos by using CNNs algorithm

## Setting up
```js
import { PixelDetection } from "./classes/artificial_intelligence.class.js";
const detection = new PixelDetection({
//Options...
})
```

## Options
| Name | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| targetSize | Number | `256` | Square target dimension (px) for analysis. |
| resizeMode | String | `'contain'` | Canvas fitting strategy |
| grayscale | Boolean | `true` | Convert to grayscale before metrics. |
| weights | Object | `{}` | Metric weights; keys: mse, psnr, ssim, hist, phash. |
| videoFrameSamples | Number | `12` | Number of frames to sample when comparing videos. |
| maxPSNR | Number | `60` | Upper bound to normalize PSNR (dB) into [0..1]. |

## Demo code
```js
// PixelDetector
import { PixelDetection } from "./classes/artificial_intelligence.class.js";
const detect = new PixelDetection({
    targetSize: 256,
    resizeMode: 'contain',
    grayscale: true,
    videoFrameSamples: 12,
    weights: {mse: 1, psnr: 1, ssim: 2, hist: 1, phash: 2},
    maxPSNR: 60
});

const x = await detect.compare(
    'Image1|Video1',
    'Image2|Video2'
);

console.log(x);
```