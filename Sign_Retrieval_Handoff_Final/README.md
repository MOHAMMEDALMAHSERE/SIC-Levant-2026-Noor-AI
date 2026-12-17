# Sign Video Retrieval Handoff

This folder contains the sign-video retrieval component prepared for integration into the team's existing application.

- `INTEGRATION_GUIDE.md`: Step-by-step backend and frontend integration instructions, including package imports and a verification checklist.
- `backend/`: Runtime Python modules, dictionary, SQLite database, dependencies, and 203 MP4 video files.
- `frontend/`: React lookup component.
- `evaluation/`: Evaluation dataset, script, and recorded results. These are supporting materials and are not required to run the API.

Start with `INTEGRATION_GUIDE.md`. The team should copy the backend as a Python package into its existing FastAPI project, register the router and static video directory in the existing app, configure CORS, and set the React component's API base URL.
