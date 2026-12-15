
from flask import Flask, render_template, request, jsonify
import pandas as pd
from urllib.parse import urlparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# --------------------------------
# 1. LOAD DATASET
# --------------------------------

df = pd.read_csv("dataset/jobs.csv")

# Remove fraudulent jobs
if "fraudulent" in df.columns:
    df = df[df["fraudulent"].astype(str) == "0"]

df = df.fillna("")
df = df.head(3000).copy()


# --------------------------------
# 2. HELPER FUNCTION
# --------------------------------

def get_value(row, column):
    if column in df.columns:
        return str(row[column]).strip()
    return ""


# Detect application URL column
url_columns = [
    "application_url",
    "apply_url",
    "job_url",
    "url"
]

url_column = next(
    (col for col in url_columns if col in df.columns),
    None
)


# --------------------------------
# 3. PREPARE JOB DATA
# --------------------------------

jobs = []

for index, row in df.iterrows():

    title = get_value(row, "title")

    location = get_value(row, "location")

    description = get_value(row, "description")

    requirements = get_value(row, "requirements")

    company_profile = get_value(row, "company_profile")

    company = "Company information unavailable"

    required_experience = get_value(
        row, "required_experience"
    )

    application_url = (
        get_value(row, url_column)
        if url_column else ""
    )

    # Keep only valid HTTP/HTTPS links
    parsed_url = urlparse(application_url)

    if parsed_url.scheme not in ("http", "https"):
        application_url = ""
    elif not parsed_url.netloc:
        application_url = ""

    job_text = (
        title + " " +
        description + " " +
        requirements
    )

    jobs.append({
        "title": title if title else "Job Title Not Available",
        "company": company,
        "location": location if location else "Not specified",
        "description": description,
        "requirements": requirements,
        "company_profile": company_profile,
        "skills": requirements if requirements else description,
        "job_text": job_text,
        "experience": required_experience,
        "apply_url": application_url
    })


# --------------------------------
# 4. TF-IDF MODEL
# --------------------------------

job_documents = [job["job_text"] for job in jobs]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=20000
)

job_vectors = vectorizer.fit_transform(job_documents)


# --------------------------------
# 5. SKILL EXTRACTION
# --------------------------------

skill_list = [
    "python", "java", "javascript", "html", "css",
    "flask", "django", "react", "node.js",
    "machine learning", "deep learning",
    "artificial intelligence", "scikit-learn",
    "pandas", "numpy", "sql", "mysql",
    "mongodb", "excel", "data analysis",
    "data visualization", "statistics",
    "c++", "c#", "php", "bootstrap",
    "tensorflow", "pytorch", "aws",
    "communication", "project management",
    "linux", "git", "rest api"
]


def extract_skills(text):

    text = text.lower()

    found = set()

    for skill in skill_list:
        if skill in text:
            found.add(skill)

    return found


# --------------------------------
# 6. EXPERIENCE SCORE
# --------------------------------

def experience_score(candidate_exp, required_exp):

    required_exp = required_exp.lower()

    experience_levels = {
        "internship": 0,
        "entry level": 0,
        "associate": 1,
        "mid-senior level": 3,
        "director": 5,
        "executive": 7
    }

    required_years = 0

    for level in experience_levels:
        if level in required_exp:
            required_years = experience_levels[level]
            break

    if required_years == 0:
        return 100

    return min(
        candidate_exp / required_years * 100,
        100
    )


# --------------------------------
# 7. HOME PAGE
# --------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------
# 8. JOB MATCHING AND SEARCH API
# --------------------------------

@app.route("/api/match", methods=["POST"])
def match_jobs():

    data = request.get_json()

    name = data.get("name", "").strip()

    user_skills = data.get("skills", "").strip().lower()

    title_filter = data.get("title", "").strip().lower()

    location_filter = data.get("location", "").strip().lower()

    try:
        experience = float(data.get("experience", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid experience"}), 400

    if not name or not user_skills:
        return jsonify({"error": "Please enter your profile details"}), 400

    if experience < 0:
        return jsonify({"error": "Invalid experience"}), 400

    # Candidate TF-IDF vector
    candidate_vector = vectorizer.transform([user_skills])

    # Calculate similarity against all jobs
    similarity = cosine_similarity(
        candidate_vector,
        job_vectors
    )[0]

    candidate_skills = extract_skills(user_skills)

    results = []

    for i in range(len(jobs)):

        job = jobs[i].copy()

        # Filter by job title
        if title_filter and title_filter not in job["title"].lower():
            continue

        # Filter by location
        if location_filter and location_filter not in job["location"].lower():
            continue

        required_skills = extract_skills(job["skills"])

        matching_skills = sorted(
            candidate_skills.intersection(required_skills)
        )

        missing_skills = sorted(
            required_skills - candidate_skills
        )

        skill_score = similarity[i] * 100

        exp_score = experience_score(
            experience,
            job["experience"]
        )

        final_score = (
            0.8 * skill_score +
            0.2 * exp_score
        )

        job["match"] = round(final_score, 2)

        job["matching_skills"] = matching_skills

        job["missing_skills"] = missing_skills

        job["required_experience"] = job["experience"]

        # Keep job description and requirements for details
        job["description"] = (
            job["description"][:2000]
            if job["description"] else "Description not available"
        )

        job["requirements"] = (
            job["requirements"][:1500]
            if job["requirements"] else "Requirements not available"
        )

        # Remove internal ML fields
        job.pop("job_text")
        job.pop("skills")
        job.pop("experience")

        results.append(job)

    # Rank jobs by match percentage
    results.sort(
        key=lambda x: x["match"],
        reverse=True
    )

    return jsonify({
        "candidate": {
            "name": name,
            "experience": experience,
            "skills": user_skills
        },
        "total_jobs": len(results),
        "jobs": results[:20]
    })


if __name__ == "__main__":
    app.run(debug=True)
