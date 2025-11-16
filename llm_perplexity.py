import os
import glob
import csv
from langchain_community.chat_models import ChatPerplexity
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from pydantic import BaseModel, Field

# Ensure you have an environment variable named PERPLEXITY_API_KEY with your key
# You can load it from a .env file using:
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

# 2. Set up the language model with structured output
# This binds the Pydantic model to the LLM, forcing it to return JSON in the specified format.
llm = ChatPerplexity(model="sonar", temperature=0.1, pplx_api_key=os.getenv("PERPLEXITY_API_KEY"))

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
    2. Knowledge gained from the conversation, suitable for a vector database and semantic search. If no valuable information exists, set to 'nothing valuable'.
    Remember: DO NOT use web search results."""),
    few_shot_block,
    ("human", "{text_content}")
])

# 4. Combine the prompt and the structured LLM into a chain
chain = prompt | structured_llm

def process_text_files(directory: str, output_csv_file: str = "scholarship_info_perplexity.csv"):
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
        csv_writer.writerow(["Date", "File", "Province", "Topic", "Summary for Semantic Search"])
        print(f"Created CSV file: {output_csv_file}")

        for file_path in txt_files:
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
                result = chain.invoke({"text_content": content})

                # Write the structured result to the CSV file
                csv_writer.writerow([
                    date_str,
                    file_name,
                    os.path.basename(directory),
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
    target_directory = "out2\بورس سایر استان‌ها"
    process_text_files(target_directory)
