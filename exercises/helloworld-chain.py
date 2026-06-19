from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def main():
    information = """Alexandria Ocasio-Cortez[c] (born October 13, 1989), also known as AOC, is an American politician and activist who has served since 2019 as the U.S. representative for New York's 14th congressional district. She is a member of the Democratic Party and the Democratic Socialists of America.

Ocasio-Cortez was first elected to Congress in 2018, drawing national attention after defeating Democratic Caucus chair and 10-term incumbent Joe Crowley in the Democratic primary election. Crowley's defeat was widely regarded as the biggest primary upset that year.[5][6][7] Ocasio-Cortez was reelected in 2020, 2022, and 2024.

Taking office at age 29, Ocasio-Cortez is the youngest woman ever elected to Congress. She was also, alongside Rashida Tlaib, one of the first two female members of the Democratic Socialists of America (DSA) elected to Congress.[8][9] Ocasio-Cortez has been described as progressive,[10] left-wing,[11] left-wing populist,[12] and far-left.[13] She advocates a progressive platform that includes support for worker cooperatives, Medicare for All, tuition-free public colleges, a jobs guarantee, a Green New Deal, and abolishing ICE.[14] She is a leader of the left-wing faction of the Democratic Party and a member of the "Squad", an informal progressive congressional bloc."""

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary of the person in 2 sentences.
    2. A list of 2 interesting facts about the person."""

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.0)

    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})

    print(response.text)


if __name__ == "__main__":
    main()
