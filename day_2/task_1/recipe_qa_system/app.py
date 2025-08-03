import streamlit as st
from agents.recipe_agent import RecipeAgent
from config import Config

def initialize_agent():
    """Initialize the agent and store it in session state"""
    if 'recipe_agent' not in st.session_state:
        st.session_state.recipe_agent = RecipeAgent()
        st.session_state.chat_history = []
        st.success("✅ Agent initialized with memory!")

def main():
    st.title("🍳 Recipe QA System")
    st.write("Ask about recipes, ingredients, preparation steps, or substitutes!")
    
    # Initialize agent in session state
    initialize_agent()
    
    # Sidebar for chat management
    with st.sidebar:
        st.header("Chat Management")
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            # Reinitialize agent to clear memory
            st.session_state.recipe_agent = RecipeAgent()
            st.success("Chat history cleared!")
            st.rerun()
        
        st.write(f"**Messages in chat:** {len(st.session_state.chat_history)}")
        
        # Debug section
        with st.expander("🔧 Debug Info"):
            st.write("**Memory Status:**")
            st.write(f"- Agent initialized: {'recipe_agent' in st.session_state}")
            st.write(f"- Chat history length: {len(st.session_state.chat_history)}")
            if 'recipe_agent' in st.session_state:
                st.write(f"- Memory object: {type(st.session_state.recipe_agent.memory)}")
                st.write(f"- Memory key: {st.session_state.recipe_agent.memory.memory_key}")
    
    # Main chat area
    st.header("💬 Chat")
    
    # Display chat history in a more organized way
    if st.session_state.chat_history:
        st.write("**Previous Conversation:**")
        for i, (question, answer) in enumerate(st.session_state.chat_history):
            with st.container():
                st.markdown(f"**Q{i+1}:** {question}")
                st.markdown(f"**A{i+1}:** {answer}")
                st.divider()
    
    # User input area
    st.write("**Ask your question:**")
    user_query = st.text_input("", placeholder="e.g., What's a vegan substitute for cream in pasta?")
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🚀 Get Answer", type="primary"):
            if user_query:
                with st.spinner("🤔 Thinking..."):
                    # Get response from agent (memory is maintained in the agent)
                    response = st.session_state.recipe_agent.process_query(user_query)
                    
                    # Store in chat history
                    st.session_state.chat_history.append((user_query, response))
                    
                    # Display the response
                    st.success("✅ Answer generated!")
                    st.markdown("**Answer:**")
                    st.markdown(response)
                    
                    # Rerun to update the chat history display
                    st.rerun()
            else:
                st.error("Please enter a question.")
    
    # Add some helpful tips
    with st.expander("💡 Tips for better conversations"):
        st.write("""
        - **Ask follow-up questions** to continue the conversation
        - **Be specific** about ingredients or techniques
        - **Try substitution questions** like "What can I use instead of eggs?"
        - **Ask about cooking methods** like "How do I properly dice an onion?"
        - **The system remembers** your previous questions for context!
        """)
        
        st.write("**Example conversation flow:**")
        st.write("1. 'What's a vegan substitute for cream?'")
        st.write("2. 'How much should I use for 4 servings?'")
        st.write("3. 'Will it work in a white sauce?'")

if __name__ == "__main__":
    main()