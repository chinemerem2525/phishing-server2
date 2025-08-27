const mongoose = require('mongoose');

const PredictionSchema = new mongoose.Schema({
  subject: String,
  body: String,
  result: {
    label: String,
    probabilities: [
      {
        label: String,
        score: Number
      }
    ]
  },
  createdAt: { type: Date, default: Date.now }
});

module.exports = mongoose.model('Prediction', PredictionSchema);
