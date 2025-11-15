import os
import glob
import csv
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# Ensure you have an environment variable named OPENAI_API_KEY with your key
# You can load it from a .env file using:
from dotenv import load_dotenv
load_dotenv()

# 1. Define the desired output structure using Pydantic
class ScholarshipInfo(BaseModel):
    """Extracted information about scholarship discussions."""
    province: Optional[str] = Field(
        description="The province being discussed regarding the scholarship. If not specified, return None."
    )
    topic: str = Field(
        description="The primary topic of the conversation (e.g., 'Application Process', 'Eligibility Criteria', 'Financial Details')."
    )
    summary_for_semantic_search: str = Field(
        description="A dense, fact-rich summary of the key questions, answers, and knowledge shared. This should be optimized for retrieval in a semantic search task."
    )

# 2. Set up the language model with structured output
# This binds the Pydantic model to the LLM, forcing it to return JSON in the specified format.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
structured_llm = llm.with_structured_output(ScholarshipInfo)

# 3. Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert analyst tasked with summarizing discussions about scholarships from text files.
    Your goal is to extract specific information and create a high-quality summary for a future AI assistant.
    The output must be in Persian.
    Analyze the provided text and extract the following:
    1. The Italian province the scholarship discussion is about.
    2. The main topic of the discussion.
    3. A rich, dense summary of the key knowledge, questions, and answers, suitable for a vector database and semantic search."""),
    ("human", "{text_content}")
])

# 4. Combine the prompt and the structured LLM into a chain
chain = prompt | structured_llm

def process_text_files(directory: str, output_csv_file: str = "scholarship_info.csv"):
    """
    Iterates through .txt files in a directory, analyzes their content,
    and saves the structured output to a CSV file.
    """
    # Find all .txt files in the specified directory
    txt_files = glob.glob(os.path.join(directory, "*.txt"))

    if not txt_files:
        print(f"No .txt files found in the directory: {directory}")
        return

    with open(output_csv_file, 'w', newline='', encoding='utf-8') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write the header
        csv_writer.writerow(["File", "Province", "Topic", "Summary for Semantic Search"])
        print(f"Created CSV file: {output_csv_file}")

        for file_path in txt_files:
            file_name = os.path.basename(file_path)
            print(f"--- Processing file: {file_name} ---")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                if not content.strip():
                    print("File is empty. Skipping.")
                    continue

                # Invoke the chain with the file content
                result = chain.invoke({"text_content": content})

                # Write the structured result to the CSV file
                csv_writer.writerow([
                    file_name,
                    result.province,
                    result.topic,
                    result.summary_for_semantic_search
                ])
                print(f"Successfully processed and saved data for {file_name}")

            except Exception as e:
                print(f"An error occurred while processing {file_path}: {e}\n")
    
    print(f"\nProcessing complete. Results saved to {output_csv_file}")

if __name__ == "__main__":
    # IMPORTANT: Replace '.' with the path to the directory containing your .txt files.
    # For example: 'C:/Users/YourUser/Documents/ScholarshipChats'
    # Using '.' will search in the current directory where the script is run.
    target_directory = "./out"
    process_text_files(target_directory)