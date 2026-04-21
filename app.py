from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import spacy
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Setup ─────────────────────────────────────────────
nltk.download('punkt', quiet=True)

app = Flask(__name__, static_folder='static')
CORS(app)

nlp = spacy.load('en_core_web_sm')


# ── NLP Helpers ───────────────────────────────────────

def preprocess(text):
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    ]
    return doc, tokens, ' '.join(tokens)


def get_top_terms(clean_text):
    dummy_corpus = [
        "software engineering web development programming",
        "finance accounting business analysis",
        "medical healthcare clinical trials",
        clean_text
    ]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50)
    tfidf_matrix = vectorizer.fit_transform(dummy_corpus)

    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix[-1].toarray()[0]

    terms = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)
    return [(t, s) for t, s in terms if s > 0][:15]


# ── Question Generator ─────────────────────────────────

def generate_questions(doc, top_tfidf_terms):
    questions = []
    seen = set()

    tfidf_words = set(t.lower() for t, _ in top_tfidf_terms)
    bad_words = {"american", "game", "football", "season", "champion", "bowl"}

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if len(sent_text.split()) < 6:
            continue

        lower = sent_text.lower()

        # ── NER (only useful ones)
        for ent in sent.ents:
            if ent.label_ == "DATE":
                q = "When was the event held?"

            elif ent.label_ in ("GPE", "LOC", "FAC"):
                q = "Where was the event held?"

            else:
                continue

            if q not in seen:
                questions.append(("NER", q, sent_text))
                seen.add(q)

        # ── defeated pattern (cleaned)
        if "defeated" in lower:
            parts = sent_text.split("defeated")

            if len(parts) == 2:
                subj = parts[0].strip()
                obj = parts[1].strip()

                # clean object
                obj = re.split(r"\bto\b|\bfor\b|\bat\b", obj)[0]
                obj = re.sub(r"\d+\s?[–-]\s?\d+", "", obj)
                obj = obj.strip(" ,.")

                # clean subject
                subj_words = [w for w in subj.split() if w.lower() not in bad_words]
                subj = " ".join(subj_words[-3:])

                if obj:
                    q1 = f"Who defeated {obj}?"
                    if q1 not in seen:
                        questions.append(("DEP", q1, sent_text))
                        seen.add(q1)

                if subj:
                    q2 = f"Who did {subj} defeat?"
                    if q2 not in seen:
                        questions.append(("DEP", q2, sent_text))
                        seen.add(q2)

        # ── score pattern
        if re.search(r"\d+\s?[–-]\s?\d+", sent_text):
            q = "What was the final score of the game?"
            if q not in seen:
                questions.append(("DEP", q, sent_text))
                seen.add(q)

        # ── TF-IDF (restricted)
        for token in sent:
            word = token.text.lower()

            if (
                token.lemma_.lower() in tfidf_words
                and token.pos_ == "NOUN"
                and word not in bad_words
                and len(word) > 5
            ):
                q = f"What is {token.text}?"
                if q not in seen:
                    questions.append(("TF-IDF", q, sent_text))
                    seen.add(q)
                break

        # ── fallback (safe)
        subj = None

        for token in sent:
            if (
                token.dep_ == "nsubj"
                and not token.is_stop
                and token.text.lower() not in bad_words
            ):
                subj = token.text

        if subj:
            q = f"What did {subj} do?"
            if q not in seen:
                questions.append(("DEP", q, sent_text))
                seen.add(q)

    return questions


# ── Routes ─────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/generate', methods=['POST'])
def generate():
    data = request.get_json()
    passage = data.get('passage', '').strip()

    if not passage:
        return jsonify({'error': 'No passage provided'}), 400

    doc, tokens, clean = preprocess(passage)
    top_terms = get_top_terms(clean)
    questions = generate_questions(doc, top_terms)

    result = [
        {
            'question': q,
            'strategy': strategy
        }
        for strategy, q, _ in questions
    ]

    return jsonify({
        'questions': result,
        'passage_words': len(passage.split()),
        'top_terms': [t for t, _ in top_terms[:8]]
    })


# ── Run ────────────────────────────────────────────────

if __name__ == '__main__':
    print("✅ Running at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)