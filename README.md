# Text Modeling with Naive Bayes

A text classification pipeline that automatically sorts user feedback from a transit app into departments (`app_experience`, `navigation_issues`, `service_updates`) using Bag of Words, TF-IDF, and Multinomial Naive Bayes.

**Highlights:**
- Preprocessed and vectorized 197 feedback messages
- Compared Bag of Words vs TF-IDF features
- Tuned model with GridSearchCV (best CV score: 0.83)
- Achieved 72.5% test accuracy with TF-IDF + Naive Bayes
- Built a `classify_feedback()` function to predict department + confidence for new messages

**Tech:** Python, pandas, scikit-learn, NLTK
