# Semantic Grounding Repository

## Project Overview

## Data Processing
- data_preprocessing.ipynb takes in audio segments, video files from annotated_using_kipp_annotations_active_learning, and filename to transcription text dictionary.  It connects gesture category, video file, audio segment, and text transcription.  It creates gesture category histograms containing word-to-word frequency

- 2_data_preprocessing.ipynb is similar to data_preprocessing except it operates on whole audio files.  It takes in whole audio filenames, with each transcribed text having its own timestamp. It then matches audio segments and whole audio transcriptions.  If an individual word's timestamps are "within" the audio segment timestamps, the word is included.  How you define "within" is a hyperparameter; overlap+padding seems to have the best result.  Audio segments are annotated based on gestures, so words may be cut off; this is why the hyperparameter is needed. We now have the transcribed audio segments and can follow the pipeline used in data_preprocessing.  


## Audio transcription details
Audio transcription model (OpenAI Whisper Large V3): https://huggingface.co/openai/whisper-large-v3

Discussion about Whisper's error-rate: https://loronote.com/en/blog/how-accurate-is-whisper

- Audio_to_Text.ipynb used for testing transcription of audio segments with whisper-large-v3
- Audio_to_Text.py used for processing all audio segments

Audio segments are around 1-2 seconds; audio-to-text models struggle with limited context.
- 2_Whole_Audio_to_Text.py processes the whole audio files.  However, my computer could not handle any files > 110MB
- 3_Large_Whole_Audio_to_Text.py processes large whole audio files.  It splits audio at silence points and processes the sections.  It then adds the timestamp offset from splitting back so that the individual word timestamps are correct.  This effectively creates the same resulting audio transcriptions as 2_Whole_Audio_to_Text.


## Word Similarity
Text Embedding model (BAAI/bge-m3): https://huggingface.co/BAAI/bge-m3

- word_similarity.ipynb takes in filename, category, and transcription.  We construct a bag of words and word frequency for each gesture category.  We use BAAI/bge-m3 to create text embeddings for each word and use cosine similarity to create a similarity matrix comparing similarity between each word with all other words and plot as a heatmap.  We then, for each category, aggregate or find the mean of all similarity scores higher than some threshold(sum all upper triangular similarity scores > threshold to get scores of all word pairs). Consider removing unknowns.


## Plots
- Gesture_Category_to_Word_Frequencey_plots - created in 2_data_preprocessing.ipynb.  Histograms.  One for each gesture category. y-axis is number of occurences, x-axis is word.  Shows the words from the audio and video files that were annotated for that gesture category.  Shows which words appear in which gesture category and the frequency.

- Gesture_Category_to_Word_Similiarity_Matrix - created in word_similarity.ipynb. Heatmaps. One for each gesture category. Compares each word with all other words in the gesture category using cosine similarity. (Not in this repo, can be found in shared google drive folder.)

- Gesture_Category_to_Similarity_Score_Plots - created in word_similarity.ipynb.  Histogram. y-axis is the similarity score; the x-axis is every gesture category.  Shows which gesture categories have words that have high similarity with each other.