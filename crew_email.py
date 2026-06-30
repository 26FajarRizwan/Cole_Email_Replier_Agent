"""CrewAI agents and tasks for cold email reply generation."""

from crewai import Agent, Crew, LLM, Process, Task


def build_llm(provider: str, api_key: str, model: str) -> LLM:
    if provider == "Groq":
        return LLM(
            model=model,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
    return LLM(model=model, api_key=api_key)


def create_email_crew(
    provider: str,
    api_key: str,
    model: str,
    company_context: dict,
    stream: bool = True,
) -> Crew:
    llm = build_llm(provider, api_key, model)

    analyst = Agent(
        role="Email Analyst",
        goal=(
            "Analyze incoming business emails and extract intent, tone, "
            "questions, objections, and action items."
        ),
        backstory=(
            "You are an expert B2B communication analyst who reads between "
            "the lines of sales and partnership emails."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    writer = Agent(
        role="Cold Email Reply Specialist",
        goal=(
            "Write concise, persuasive email replies that move the "
            "conversation toward a meeting or next step."
        ),
        backstory=(
            "You craft high-converting cold email replies for startups and "
            "sales teams. You match the sender's tone, address every point, "
            "and always include a clear call to action."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    ctx = company_context
    company_block = f"""
Company: {ctx.get('company_name', 'Our Company')}
Industry: {ctx.get('industry', 'N/A')}
Product/Service: {ctx.get('product', 'N/A')}
Value Proposition: {ctx.get('value_prop', 'N/A')}
Sender Name: {ctx.get('sender_name', 'Sales Team')}
Sender Email: {ctx.get('sender_email', 'sales@company.com')}
Reply Tone: {ctx.get('tone', 'Professional')}
Additional Notes: {ctx.get('notes', 'None')}
""".strip()

    analyze_task = Task(
        description=(
            "Analyze this incoming email from a prospect or company:\n\n"
            "--- INCOMING EMAIL ---\n"
            "{incoming_email}\n"
            "--- END EMAIL ---\n\n"
            "Identify: sender intent, key questions, objections, urgency, "
            "and recommended reply strategy."
        ),
        expected_output=(
            "A structured brief with: Intent, Key Points, Questions to "
            "Answer, Objections, Recommended Strategy (bullet points)."
        ),
        agent=analyst,
    )

    reply_task = Task(
        description=(
            "Using the analysis and company context below, write a complete "
            "email reply ready to send.\n\n"
            f"--- COMPANY CONTEXT ---\n{company_block}\n--- END CONTEXT ---\n\n"
            "Rules:\n"
            "- Address every question and objection from the incoming email\n"
            "- Match the requested tone\n"
            "- Keep it under 200 words unless complexity requires more\n"
            "- Include a subject line on the first line as: Subject: ...\n"
            "- Sign off with the sender name from context\n"
            "- Do not invent pricing or facts not in the context\n"
        ),
        expected_output=(
            "A ready-to-send email with Subject line, greeting, body "
            "paragraphs, call to action, and signature."
        ),
        agent=writer,
        context=[analyze_task],
    )

    return Crew(
        agents=[analyst, writer],
        tasks=[analyze_task, reply_task],
        process=Process.sequential,
        stream=stream,
        verbose=True,
    )
