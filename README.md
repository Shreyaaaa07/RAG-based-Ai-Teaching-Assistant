# How to use this RAG-based-Ai-Teaching-Assistant

## step2 - collect your videos
Move all your video files to the videos folder


## convert mp3 to json
convert all the mp3 files to json files to vectors

## step 4 - convert the json files to vectos
use the files process_json to convert thye json files to a dataframe with Embeddings and save it as a  joblib pickle

## step 5 - Read the joblib file and load it intro the memory. Then create a relevant prompt as per the user query and feed it to the LLM

