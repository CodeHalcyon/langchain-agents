from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
import os

# Load environment variables
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    task="text-generation"
)

# Streamlit page configuration
st.set_page_config(
    page_title="Code Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Code Analysis Assistant")
st.markdown("Upload your code file and get detailed analysis and feedback!")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage("You are a helpful coding assistant.")
    ]

if "model" not in st.session_state:
    st.session_state.model = ChatHuggingFace(llm=llm)

if "file_analyzed" not in st.session_state:
    st.session_state.file_analyzed = False

if "code_content" not in st.session_state:
    st.session_state.code_content = ""

# Sidebar for file upload
with st.sidebar:
    st.header("📁 Upload Code File")
    uploaded_file = st.file_uploader(
        "Choose a code file",
        type=['py', 'java', 'js', 'cpp', 'c', 'cs', 'php', 'rb', 'go', 'rs', 'txt','jsx'],
        help="Upload your code file for analysis"
    )
    
    if uploaded_file is not None:
        # Read the uploaded file
        code_content = uploaded_file.read().decode('utf-8')
        st.session_state.code_content = code_content
        
        if not st.session_state.file_analyzed:
            st.success(f"File '{uploaded_file.name}' uploaded successfully!")
            
            # Display file preview
            with st.expander("📄 File Preview"):
                st.code(code_content, language='auto')
            
            # Analyze button
            if st.button("🔍 Analyze Code", type="primary"):
                with st.spinner("Analyzing your code..."):
                    # Create the prompt template
                    prompt = PromptTemplate(
                        template="""You are a highly skilled and helpful coding assistant.
When I provide you with code, you will:
1. Analyze the code deeply, identifying the overall structure, approach, and logic used.
2. Describe my coding approach, explaining what I intended to do and how I went about solving the problem.
3. Identify issues in the code, including bugs, logical errors, anti-patterns, or suboptimal practices.
4. Provide recommendations for improvement, both in terms of:
   - Code readability and structure
   - Performance: Optimizations in time and space complexity
   - Best practices: Coding style, design principles, maintainability
5. Compare my approach to alternative or more efficient strategies, if applicable.
6. Suggest ways to refactor or rewrite parts of the code to achieve better results.
7. If relevant, annotate the code snippets and provide step-by-step explanations.

Please ensure that your feedback is:
- Structured and clear
- Technically accurate
- Educational, helping me improve as a developer

Ask clarifying questions if necessary, and feel free to request additional context or requirements.

Here is the code:
{code}

After every response ask follow up questions to the user.
If the user asks something which goes against or out of the boundary of the code given, simply say "I can't answer that at the moment."
If something the user asks and you think it is out of the scope of this code, then simply say "I can't answer it at the moment."
""",
                        input_variables=['code']
                    )
                    
                    # Format the prompt with the code
                    formatted_prompt = prompt.format(code=code_content)
                    
                    # Add to chat history and get analysis
                    st.session_state.chat_history.append(HumanMessage(formatted_prompt))
                    
                    try:
                        res = st.session_state.model.invoke(st.session_state.chat_history)
                        st.session_state.chat_history.append(AIMessage(res.content))
                        st.session_state.file_analyzed = True
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error analyzing code: {str(e)}")

# Main chat interface
if st.session_state.file_analyzed:
    st.header("💬 Chat with Code Assistant")
    
    # Display chat history (excluding system message and initial code)
    chat_container = st.container()
    
    with chat_container:
        # Show only the AI responses and user queries (skip system and initial code message)
        for i, message in enumerate(st.session_state.chat_history):
            if i == 0:  # Skip system message
                continue
            elif i == 1:  # Skip initial code message
                continue
            elif isinstance(message, AIMessage):
                with st.chat_message("assistant"):
                    st.markdown(message.content)
            elif isinstance(message, HumanMessage) and i > 1:  # Skip the initial code message
                with st.chat_message("user"):
                    st.markdown(message.content)
    
    # Chat input
    user_input = st.chat_input("Ask questions about your code...")
    
    if user_input:
        # Add user message to chat history
        st.session_state.chat_history.append(HumanMessage(user_input))
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    res = st.session_state.model.invoke(st.session_state.chat_history)
                    st.session_state.chat_history.append(AIMessage(res.content))
                    st.markdown(res.content)
                except Exception as e:
                    st.error(f"Error getting response: {str(e)}")

else:
    # Show instructions when no file is analyzed
    st.info("👈 Please upload a code file from the sidebar to get started!")
    
    # Show example of what the assistant can do
    st.header("🎯 What This Assistant Can Do")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Code Analysis")
        st.markdown("""
        - **Structure Analysis**: Understand your code's architecture
        - **Logic Review**: Examine your problem-solving approach
        - **Bug Detection**: Identify potential issues and errors
        - **Performance Review**: Analyze time/space complexity
        """)
    
    with col2:
        st.subheader("💡 Recommendations")
        st.markdown("""
        - **Best Practices**: Follow coding standards
        - **Refactoring Tips**: Improve code quality
        - **Alternative Solutions**: Explore different approaches
        - **Educational Feedback**: Learn and grow as a developer
        """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and LangChain")