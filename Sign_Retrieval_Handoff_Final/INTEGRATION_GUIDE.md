# Sign Video Retrieval – Integration Guide

## 1. Overview

This handoff contains a reusable sign-video retrieval component. It accepts Arabic text and returns matching Sign IDs, video URLs, and sentence-analysis details.

The component is intended to be integrated into the team's existing FastAPI and React applications. It does **not** replace the team's application entry point and does not require creating a second FastAPI application.

### Handoff Structure

```text
Sign_Retrieval_Handoff/
├── INTEGRATION_GUIDE.md
├── README.md
├── backend/
│   ├── __init__.py
│   ├── concepts.py
│   ├── sign_lookup.py
│   ├── sign_router.py
│   ├── signs_template.json
│   ├── signs.db
│   ├── requirements.txt
│   └── videos/                 # 203 MP4 files
├── frontend/
│   └── SignLookup.jsx
└── evaluation/                 # Evaluation material; not needed at runtime
    ├── README.md
    ├── evaluation_cases.json
    ├── evaluation_recall_at_k.py
    ├── evaluation_results_recall_at_k.csv
    └── evaluation_summary_recall_at_k.json
```

The `backend/` directory contains the runtime files. The `frontend/` directory contains the React component. The `evaluation/` directory contains supporting evaluation files and is not needed to run the API.

## 2. Backend Setup

### 2.1 Copy the backend folder into the existing project

Recommended: copy the complete handoff `backend/` folder into the team's backend source package and rename the destination folder to `sign_retrieval` if needed.

For example:

```text
team-project/
└── app/
    ├── __init__.py
    ├── main.py
    └── sign_retrieval/
        ├── __init__.py
        ├── concepts.py
        ├── sign_lookup.py
        ├── sign_router.py
        ├── signs_template.json
        ├── signs.db
        ├── requirements.txt
        └── videos/
```

Keep `sign_router.py`, `sign_lookup.py`, `concepts.py`, `signs_template.json`, `signs.db`, and the `videos/` directory together. The code resolves the dictionary, database, and videos relative to `sign_lookup.py`.

The included `__init__.py` files and relative-import logic support importing this code as a Python package. The modules also retain support for flat imports when the backend directory itself is on Python's module search path.

### 2.2 Install dependencies

From the project root, install the component dependencies:

```bash
pip install -r app/sign_retrieval/requirements.txt
```

Adjust the path if the component was copied to a different location. If the team manages dependencies centrally, add the packages listed in `requirements.txt` to the existing backend dependency file instead of maintaining a separate installation step.

The Sentence Transformer model may be downloaded the first time the backend starts. The server environment must have internet access during the first download, or the model must be made available in its local cache beforehand.

## 3. Register the Router and Serve Videos

In the team's **existing** FastAPI application entry point (for example, `app/main.py`), import the router and video directory from the package. For the example folder structure above:

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.sign_retrieval.sign_router import (
    router as sign_router,
    VIDEO_DIR,
)

app = FastAPI()

# Register the sign lookup API endpoint.
app.include_router(sign_router)

# Make the MP4 files accessible to browsers.
app.mount(
    "/sign-videos",
    StaticFiles(directory=str(VIDEO_DIR)),
    name="sign-videos",
)
```

**Integration note:** `app = FastAPI()` above only illustrates where the router is registered. If the team already has an `app` instance, do not create another one; add only the import, `app.include_router(sign_router)`, and `app.mount(...)` to the existing application.

If the component folder is placed elsewhere, update the Python import path to match its package location. For example, if `sign_router.py` is directly beside `main.py` and that directory is on the Python path, the flat import is:

```python
from sign_router import router as sign_router, VIDEO_DIR
```

The `/sign-videos` mount is required. The API returns URLs under this path, and the browser uses the static mount to retrieve each MP4 file.

## 4. API Endpoint

**Method:** `POST`  
**Path:** `/api/sign/lookup`

Request body:

```json
{
  "text": "أريد تناول المثلجات"
}
```

Example response (shortened):

```json
{
  "status": "success",
  "sign_ids": ["food", "ice-cream"],
  "videos": [
    {
      "sign_id": "food",
      "url": "http://localhost:8000/sign-videos/food.mp4"
    },
    {
      "sign_id": "ice-cream",
      "url": "http://localhost:8000/sign-videos/ice-cream.mp4"
    }
  ],
  "missing_units": [],
  "missing_videos": [],
  "analysis": {
    "total_words": 3,
    "recognized_words_count": 2,
    "unrecognized_words_count": 0,
    "ignored_words_count": 1
  }
}
```

The `analysis` object also contains phrase-level details, word-level classifications, coverage percentages, and video-availability information. Its fields are described in Section 9.

## 5. Frontend Setup

Copy `frontend/SignLookup.jsx` into the existing React application's source directory. Import and render it from the required page or parent component:

```jsx
import SignLookup from "./SignLookup";

<SignLookup apiBaseUrl="http://localhost:8000" />
```

Replace the example base URL with the backend address reachable from the user's browser. Do not use `localhost` when the frontend is opened on a different machine from the backend server; use the backend host or deployed API URL instead.

The `apiBaseUrl` prop overrides the component's default value (`http://localhost:8000`).

The component provides Arabic text input, sends the lookup request, displays loading and error messages, shows sentence analysis, and plays the returned sign videos.

## 6. CORS Configuration

The existing FastAPI application must allow requests from the actual React frontend origin. For local Vite development, the origin is commonly `http://localhost:5173`.

Add or update CORS configuration in the existing application:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
```

For deployment, replace the local development origins with the deployed frontend origin. If the main application already configures CORS, update its existing configuration rather than adding duplicate middleware.

## 7. Integration Verification Checklist

After adding the component to the team's project, verify the integration in this order:

1. **Install dependencies** using the backend requirements or the team's central dependency file.
2. **Start the existing FastAPI application.** For the example project structure, the command may be:

   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

   Use the team's actual ASGI module path if it differs.

3. **Open the API documentation** at `http://localhost:8000/docs` and confirm that `POST /api/sign/lookup` appears under the Sign Retrieval tag.
4. **Send a test request** using the example Arabic sentence `أريد تناول المثلجات`. Confirm that the response includes `food` and `ice-cream` under `sign_ids` and that `videos` contains video URLs.
5. **Open one returned video URL** directly in the browser. Confirm that the MP4 file loads and plays. This validates the static video route as well as the API response.
6. **Run the React frontend** and confirm that the component can submit the request, display the analysis, and play the returned videos.
7. **Check CORS** if the browser console reports a cross-origin request error. Confirm that the exact frontend origin is included in the existing FastAPI CORS configuration.

### Common Integration Issues

| Symptom | What to check |
|---|---|
| `ModuleNotFoundError` for `sign_lookup` or `concepts` | Use the package import shown in Section 3 and keep `__init__.py` in the package folder. Confirm the project root is on Python's module path. |
| API returns video URLs but the browser shows 404 | Confirm `app.mount("/sign-videos", ...)` is registered and `VIDEO_DIR` points to the component's `videos/` directory. |
| Browser reports a CORS error | Add the exact React frontend origin to the existing CORS allow-list. |
| First startup takes longer or model download fails | Allow the server to download the Sentence Transformer model or pre-cache it in the deployment environment. |
| React cannot reach the API | Set `apiBaseUrl` to the backend URL accessible from the browser and confirm the backend is running. |

## 8. Important Integration Notes

- Keep all MP4 files on the backend server inside the component's `videos/` directory. Do not move them into the React public folder.
- The MP4 files are not stored as binary data in SQLite. The database stores sign metadata and relative video paths.
- Keep `signs.db`, `signs_template.json`, and `videos/` together with the Python modules because paths are resolved relative to `sign_lookup.py`.
- The API constructs video URLs using the incoming request's base URL. Ensure that host and reverse-proxy settings produce browser-accessible URLs in deployment.
- The retrieval component maps Arabic text to available sign concepts and video clips. It is not a complete natural sign-language grammar translation system.
- The component was tested locally with a separate test setup. Integration with the team's actual application must be verified in the team's repository using Section 7.

## 9. Sentence Analysis

The API response includes an `analysis` object that provides word-level and phrase-level recognition details.

### Sentence Statistics

- `total_words`: Total number of words in the input sentence.
- `content_words_count`: Number of content words, excluding ignored words.
- `recognized_words_count`: Number of recognized words.
- `recognized_words_with_video_count`: Recognized words with available videos.
- `recognized_words_without_video_count`: Recognized words without available videos.
- `unrecognized_words_count`: Words not matched by the retrieval system.
- `ignored_words_count`: Common words excluded from content recognition.
- `recognized_phrases_count`: Number of recognized phrases.
- `available_videos_count`: Number of distinct recognized signs with available videos.
- `missing_videos_count`: Number of recognized signs without available videos.

### Coverage Metrics

- `recognition_coverage_percent`: Percentage of content words recognized by the system.
- `video_coverage_percent`: Percentage of content words covered by available sign videos.

Both coverage percentages use content words as the denominator; ignored words are excluded.

### Phrase-Level Details

Each item in `recognized_phrases` includes:

- `matched_text`: Text matched from the user's input sentence.
- `meaning`: Meaning retrieved from the sign dictionary.
- `sign_id`: Corresponding sign identifier.
- `match_type`: `exact` or `semantic`.
- `similarity`: Semantic similarity score, when applicable; exact matches use `null`.
- `video_available`: Whether the corresponding video file exists.

### Word-Level Details

The `word_analysis` list classifies each word using one of the following statuses:

- `recognized_with_video`
- `recognized_without_video`
- `unrecognized`
- `ignored`

Each word entry also includes the Sign IDs associated with recognized phrases, when applicable.

### Frontend Display

The React component displays sentence statistics and coverage percentages, recognized phrases and their meanings, matching method and semantic similarity when available, unrecognized words, ignored words, and retrieved sign videos.
