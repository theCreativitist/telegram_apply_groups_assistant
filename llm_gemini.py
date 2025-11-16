import os
import glob
import csv
from time import sleep
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


from dotenv import load_dotenv
load_dotenv()

# 1. Define the desired output structure using Pydantic
class ScholarshipInfo(BaseModel):
    """Extracted information about scholarship discussions."""
    topic: str = Field(
        description="The primary topic of the conversation (e.g., 'Application Process', 'Eligibility Criteria', 'Financial Details')."
    )
    summary: str = Field(
        description="Knowledge gained from the conversation, suitable for a vector database and semantic search. "
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.1,
    max_tokens=None,
    timeout=None,
    max_retries=3,
)

structured_llm = llm.with_structured_output(ScholarshipInfo)

examples = [
    {
        "input": """
شادی:
با معدل لیسانس۱۳/۹۰ بورسیه استانی تعلق میگیره؟
Italia con Mah Gol:
درود بورسیه استانی ارتباطی با معدل نداره
        """,
        "output": """
topic: شرایط بورسیه استانی
summary: بورسیه استانی ربطی به معدل ندارد.
        """
    },
    {
        "input": """
A Gl:
سلام، دوستان یه سوالی داشتم؛
برای استان پیه مونته، من چه زمانی و چجوری میفهمم که در نهایت قراره چقدر بورسیه میگیرم؟
البته هنوز وضعیت ویزام مشخص نیست
Sajad Askarzadeh:
زمانی که عدد ایزه شما بیاد از سمت ادیزو و هیج نقصی نداشته باشید
        """,
        "output": """
topic: زمان مشخص شدن مبلغ بورسیه استان پیه مونته
summary: مبلغ بورسیه استانی استان پیه مونته زمانی مشخص میشود که عدد ایزه فرد از سمت ادیزو صادر شده باشد و متقاضی هیچ نقصی نداشته باشد.
        """
    },
    {
        "input": """
Zahra:
سلام وقت بخیر
اون مدارکی که تائیدیه گرفتن رو علاوه بر پست کردن فیزیکی باید آپلود هم بکنیم؟
Younes:
سلام
دستور العملی که دانشگاه قرار میده رو با دقت بخونین در بیشتر مواقع هردو لازمه.
Zahra:
ندیدم پلیتو فایلی درمورد بورسیه گذاشته باشه
اگه شما دارید میشه لطف کنید بفرستید؟
Younes:
من ندارم صرفا میدونم معمولا دانشگاه یه دستور العملی برای راهنمایی میزارن
Zahra:
ممنون
ALI:
خیر
        """,
        "output": """
topic: لزوم آپلود مدارک علاوه بر پست کردن فیزیکی
summary: در بیشتر مواقع، مدارک تایید شده هم باید به صورت فیزیکی پست شوند و هم آپلود شوند. اما مهم تر از آن این است که دستور العمل دانشگاه مدنظر چه چیزی را میخواهد.
        """
    },
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot_block = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

# 3. Create the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert analyst tasked with summarizing discussions about scholarships from text files.
    Your goal is to extract specific information and create a high-quality summary for a future AI assistant.
    The output must be in Persian.
    Analyze the provided text and extract the following:
    1. The main topic of the discussion.
    2. Knowledge gained from the conversation, suitable for a vector database and semantic search. If no valuable information exists, set to 'nothing valuable'."""),
    few_shot_block,
    ("human", "{text_content}")
])

# 4. Combine the prompt and the structured LLM into a chain
chain = prompt | structured_llm

def process_text_files(directory: str):
    """
    Iterates through .txt files in a directory, analyzes their content,
    and saves the structured output to a CSV file.
    If the CSV file already exists, it skips the files that are already processed.
    """
    # Create the output filename from the directory path
    province_name = os.path.basename(directory)
    output_csv_file = f"scholarship_info_{province_name}.csv"

    # Find all .txt files in the specified directory
    all_txt_files = glob.glob(os.path.join(directory, "*.txt"))

    if not all_txt_files:
        print(f"No .txt files found in the directory: {directory}")
        return

    processed_files = set()
    # Check if the output file already exists
    if os.path.exists(output_csv_file):
        print(f"CSV file '{output_csv_file}' already exists. Reading processed files.")
        try:
            with open(output_csv_file, 'r', newline='', encoding='utf-8-sig') as csvfile:
                csv_reader = csv.reader(csvfile)
                header = next(csv_reader, None)  # Skip header
                if header:
                    try:
                        # Find the index of the 'File' column
                        file_col_index = header.index("File")
                        for row in csv_reader:
                            if len(row) > file_col_index:
                                processed_files.add(row[file_col_index])
                    except ValueError:
                        print("Warning: 'File' column not found in existing CSV. Reprocessing all files.")
        except (IOError, csv.Error) as e:
            print(f"Error reading existing CSV file: {e}. Reprocessing all files.")
            processed_files.clear()


    files_to_process = [
        f for f in all_txt_files if os.path.basename(f) not in processed_files
    ]

    if not files_to_process:
        print("No new files to process.")
        return
    
    print(f"Found {len(files_to_process)} new files to process. Skipping {len(processed_files)} that are already processed.")

    # Open in append mode if file exists, otherwise write mode (which also creates it)
    file_exists = os.path.exists(output_csv_file) and os.path.getsize(output_csv_file) > 0

    with open(output_csv_file, 'a', newline='', encoding='utf-8-sig') as csvfile:
        csv_writer = csv.writer(csvfile)
        
        # Write the header only if the file is new or empty
        if not file_exists:
            csv_writer.writerow(["Date", "File", "Content", "Province", "Topic", "Summary for Semantic Search"])
            print(f"Created or started new CSV file: {output_csv_file}")

        for file_path in files_to_process:
            sleep(4)
            file_name = os.path.basename(file_path)
            print(f"--- Processing file: {file_name} ---")
            try:
                # Extract date from filename
                try:
                    date_str = file_name.split('_')[1]
                except IndexError:
                    date_str = "N/A" # Or some other placeholder

                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                if not content.strip():
                    print("File is empty. Skipping.")
                    continue

                # Invoke the chain with the file content
                try:
                    result = chain.invoke({"text_content": content})
                except Exception as e:
                    print("\n\nSleeping for 60 seconds...")
                    sleep(60)
                    result = chain.invoke({"text_content": content})

                # Write the structured result to the CSV file
                csv_writer.writerow([
                    date_str,
                    file_name,
                    content,
                    province_name,
                    result.topic,
                    result.summary
                ])
                print(f"Successfully processed and saved data for {file_name}")

            except Exception as e:
                print(f"An error occurred while processing {file_path}: {e}\n")
    
    print(f"\nProcessing complete. Results saved to {output_csv_file}")

if __name__ == "__main__":
    # IMPORTANT: Replace '.' with the path to the directory containing your .txt files.
    # For example: 'C:/Users/YourUser/Documents/ScholarshipChats'
    # Using '.' will search in the current directory where the script is run.
    target_directory = "out2\بورس استان پیومونت"
    process_text_files(target_directory)
