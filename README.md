آ~Overview
# This project is part of SIC-Levant-2026-Noor-AI, an AI-based initiative designed to improve communication accessibility for people with hearing and visual difficulties.

My contribution focuses on Arabic Text-to-Sign Video Retrieval. The system takes an Arabic text or sentence as input, identifies relevant sign concepts, and retrieves the corresponding sign language videos.

# My Contribution

I developed a sign video retrieval component that includes:

Arabic text input processing.

Direct concept matching using a sign dictionary.

Semantic similarity search to find relevant signs when an exact match is unavailable.

Retrieval of corresponding sign video files.

Sequential video playback.

# How It Works

The user enters an Arabic word or sentence.

The system identifies known concepts using the sign dictionary.

For unmatched text, semantic search finds the closest available sign concepts.

The system retrieves the corresponding video files.

The retrieved videos are played sequentially.

# Technologies Used

Python

Sentence Transformers

paraphrase-multilingual-MiniLM-L12-v2

OpenCV

JSON

# Main Project Files

main.py – Main application entry point.

concepts.py – Extracts sign concepts from Arabic text.

search.py – Performs concept matching and semantic search.

video_player.py – Handles sequential video playback.

signs_template.json – Sign dictionary and associated phrases.

video_inventory.json – Video inventory information.

videos/ – Contains the sign language video files.

# Current Limitations

The current video dataset contains ASL sign videos, not Jordanian or Arabic Sign Language videos.

The system retrieves individual sign concepts and does not yet provide complete grammatical sign language translation.

Arabic stemming and more advanced language processing can be considered as future improvements.

# Future Improvements

Expand the sign video dataset.

Improve Arabic text normalization and processing.

Enhance semantic search accuracy.

Integrate the retrieval component into the complete Noor AI system.

# Developer: Eman Sawalha
