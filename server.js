// backend/server.js
require('dotenv').config();
const express = require('express');
const cors = require('cors');
const fs = require('fs');
const path = require('path');
const natural = require('natural');

const mongoose = require('mongoose');

const PORT = process.env.PORT || 3000;
const MONGO_URI = process.env.MONGO_URI || 'mongodb://localhost:27017/phishdetector';
const MODEL_FILE = process.env.MODEL_FILE || path.join(__dirname, 'trained_model.json');

const app = express();
app.use(cors());
app.use(express.json({ limit: '2mb' }));

// --- Mongoose models
const emailSchema = new mongoose.Schema({
  subject: String,
  body: String,
  label: { type: String, enum: ['phishing', 'legit'], required: false },
  createdAt: { type: Date, default: Date.now }
});
const modelSchema = new mongoose.Schema({
  name: String,
  json: String, // classifier JSON
  createdAt: { type: Date, default: Date.now }
});
const predictionSchema = new mongoose.Schema({
  subject: String,
  body: String,
  label: String,
  score: Number,
  all: mongoose.Schema.Types.Mixed,
  createdAt: { type: Date, default: Date.now }
});

const Email = mongoose.model('Email', emailSchema);
const ModelStore = mongoose.model('ModelStore', modelSchema);
const Prediction = mongoose.model('Prediction', predictionSchema);

// --- PhishModel wrapper
class PhishModel {
  constructor() {
    this.classifier = new natural.BayesClassifier();
    this.trained = false;
  }

  textFromEmail(email) {
    const subj = (email.subject || '').toLowerCase();
    const body = (email.body || '').toLowerCase();
    return `${subj} ${body}`.replace(/\s+/g, ' ').trim();
  }

  trainFromDataset(dataset) {
    // dataset: array of {subject, body, label}
    this.classifier = new natural.BayesClassifier();
    dataset.forEach(item => {
      const text = this.textFromEmail(item);
      this.classifier.addDocument(text, item.label);
    });
    this.classifier.train();
    this.trained = true;
  }

predict(email) {
  if (!this.trained) throw new Error('Model not trained');
  const text = this.textFromEmail(email);
  const classifications = this.classifier.getClassifications(text);

  const probabilities = classifications.map(c => ({
    label: c.label,
    score: c.value
  }));

  const best = classifications[0] || { label: 'unknown', value: 0 };
  return { label: best.label, probabilities };
}


  saveToDisk() {
    return new Promise((resolve, reject) => {
      this.classifier.save(MODEL_FILE, err => {
        if (err) return reject(err);
        resolve();
      });
    });
  }

  saveToDB(name = `model-${Date.now()}`) {
    return this.saveToDisk()
      .then(() => fs.promises.readFile(MODEL_FILE, 'utf8'))
      .then(json => ModelStore.create({ name, json }));
  }

  loadFromDisk() {
    return new Promise((resolve, reject) => {
      if (!fs.existsSync(MODEL_FILE)) return reject(new Error('Model file not found'));
      natural.BayesClassifier.load(MODEL_FILE, null, (err, classifier) => {
        if (err) return reject(err);
        this.classifier = classifier;
        this.trained = true;
        resolve();
      });
    });
  }

  loadFromDBLatest() {
    return ModelStore.findOne().sort({ createdAt: -1 }).then(doc => {
      if (!doc) throw new Error('No model in DB');
      fs.writeFileSync(MODEL_FILE, doc.json, 'utf8');
      return this.loadFromDisk();
    });
  }

  loadFromDBById(id) {
    return ModelStore.findById(id).then(doc => {
      if (!doc) throw new Error('Model not found');
      fs.writeFileSync(MODEL_FILE, doc.json, 'utf8');
      return this.loadFromDisk();
    });
  }
}

const phishModel = new PhishModel();

// --- API endpoints

app.get('/health', (req, res) => res.json({ status: 'ok' }));

// Add a labeled email to DB
app.post('/dataset', async (req, res) => {
  try {
    const { subject='', body='', label } = req.body;
    if (label && !['phishing', 'legit'].includes(label)) return res.status(400).json({ error: 'label must be "phishing" or "legit"' });
    const doc = await Email.create({ subject, body, label });
    res.json({ status: 'ok', id: doc._id });
  } catch (e) { res.status(500).json({ error: e.message }); }
});

// List dataset (optionally limit)
app.get('/dataset', async (req, res) => {
  const limit = parseInt(req.query.limit || '50', 10);
  const docs = await Email.find().sort({ createdAt: -1 }).limit(limit).lean();
  res.json(docs);
});

// Train endpoint: if body.dataset present, uses that; otherwise use labeled emails in DB
app.post('/train', async (req, res) => {
  try {
    const dataset = req.body.dataset;
    let dataToTrain;
    if (Array.isArray(dataset) && dataset.length) {
      dataToTrain = dataset;
    } else {
      dataToTrain = await Email.find({ label: { $exists: true } }).lean();
      if (!dataToTrain.length) return res.status(400).json({ error: 'No labeled emails in DB and no dataset provided' });
    }

    phishModel.trainFromDataset(dataToTrain);
    const saved = await phishModel.saveToDB('model-' + Date.now());
    res.json({ status: 'trained', count: dataToTrain.length, modelId: saved._id });
  } catch (e) { res.status(500).json({ error: e.message }); }
});

// List models saved in DB
app.get('/models', async (req, res) => {
  const docs = await ModelStore.find().sort({ createdAt: -1 }).lean().limit(50);
  res.json(docs.map(m => ({ id: m._id, name: m.name, createdAt: m.createdAt })));
});

// Load latest model from DB (populate classifier in memory)
app.post('/models/load', async (req, res) => {
  try {
    const { id } = req.body;
    if (id) await phishModel.loadFromDBById(id);
    else await phishModel.loadFromDBLatest();
    res.json({ status: 'loaded' });
  } catch (e) { res.status(500).json({ error: e.message }); }
});


app.post('/predict', async (req, res) => {
  try {
    const { subject, body } = req.body;
    if (!subject || !body) return res.status(400).json({ error: 'Missing input' });

    if (!phishModel.trained) return res.status(500).json({ error: 'Classifier not trained yet' });

    const result = phishModel.predict({ subject, body });

    // Save prediction in DB
    const prediction = new Prediction({
      subject,
      body,
      result
    });
    await prediction.save();

    res.json(result);
  } catch (err) {
    console.error("Prediction error:", err);
    res.status(500).json({ error: 'Prediction failed' });
  }
});



// View recent predictions
app.get('/predictions', async (req, res) => {
  const limit = parseInt(req.query.limit || '50', 10);
  const docs = await Prediction.find().sort({ createdAt: -1 }).limit(limit).lean();
  res.json(docs);
});

// --- DB connect + start server
async function start() {
  try {
    await mongoose.connect(process.env.MONGO_URI);
    console.log('Connected to MongoDB');
    // If DB has a saved model, load the latest model into memory automatically
    try {
      const latest = await ModelStore.findOne().sort({ createdAt: -1 });
      if (latest) {
        fs.writeFileSync(MODEL_FILE, latest.json, 'utf8');
        await phishModel.loadFromDisk();
        console.log('Loaded latest model from DB into memory.');
      } else {
        console.log('No saved model in DB yet.');
      }
    } catch (e) {
      console.warn('Could not auto-load model at startup:', e.message);
    }

    app.listen(PORT, () => console.log(`Backend listening on http://localhost:${PORT}`));
  } catch (e) {
    console.error('Failed to connect to MongoDB', e);
    process.exit(1);
  }
}
start();
