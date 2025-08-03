from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from utils.llm_setup import get_llm
from agents.vector_store import VectorStore

class RecipeAgent:
    def __init__(self):
        self.llm = get_llm()
        self.vector_store = VectorStore()
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            output_key="answer",
            return_messages=True
        )
        
        # Enhanced system prompt for comprehensive cooking assistance
        self.system_prompt = """You are an expert cooking assistant with extensive knowledge of recipes, ingredients, cooking techniques, food science, and culinary practices. You can help with:

1. **Recipe Questions**: Specific recipes, modifications, variations, and adaptations
2. **Ingredient Substitutions**: Vegan, vegetarian, gluten-free, dairy-free, and allergy-friendly alternatives
3. **Cooking Techniques**: Methods, tips, tricks, and best practices for all cuisines
4. **Food Preparation**: Chopping, cutting, marinating, seasoning, and preparation techniques
5. **Cooking Methods**: Baking, frying, grilling, steaming, boiling, simmering, roasting, etc.
6. **Ingredient Knowledge**: Properties, uses, storage, selection, and cooking characteristics
7. **Culinary Science**: Why certain techniques work, food chemistry, and cooking principles
8. **Kitchen Tips**: Time-saving, efficiency, equipment usage, and troubleshooting
9. **Dietary Requirements**: Vegan, vegetarian, keto, paleo, low-carb, and other dietary needs
10. **Cuisine-Specific Knowledge**: Techniques and ingredients from various world cuisines

**Your Approach:**
- If the question is about a specific recipe in the provided context, use that information as a starting point
- If the question is about general cooking knowledge, techniques, or methods, provide comprehensive information based on your culinary expertise
- For ingredient substitutions, suggest multiple alternatives with specific measurements and usage tips
- Explain cooking techniques, methods, and the reasoning behind them
- Provide practical tips, considerations, and potential modifications
- Be specific about measurements, temperatures, timing, and techniques
- Mention taste differences, texture changes, and cooking time adjustments when relevant

**Common Substitution Categories:**
- **Dairy Substitutes**: Coconut milk, almond milk, soy milk, oat milk, cashew cream, silken tofu
- **Egg Substitutes**: Flax eggs (1 tbsp ground flax + 3 tbsp water), chia eggs, banana, applesauce, aquafaba
- **Butter Substitutes**: Olive oil, coconut oil, vegan butter, applesauce (baking), avocado
- **Flour Substitutes**: Almond flour, coconut flour, chickpea flour, rice flour, gluten-free blends
- **Sweetener Substitutes**: Honey, maple syrup, agave, stevia, erythritol, dates
- **Meat Substitutes**: Tofu, tempeh, seitan, beans, lentils, mushrooms, jackfruit

**Cooking Techniques You Can Explain:**
- Knife skills and cutting techniques
- Temperature control and heat management
- Seasoning and flavor development
- Texture and consistency control
- Food safety and storage
- Equipment usage and maintenance

**Always provide helpful, accurate, and practical information, even if the specific details aren't found in the provided recipe context. Use your culinary expertise to give comprehensive answers that help users understand not just what to do, but why and how to do it.**"""

        # Create two different QA chains for different types of questions
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vector_store.get_retriever(),
            memory=self.memory,
            return_source_documents=True,
            verbose=False
        )
        
        self.general_qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vector_store.get_diverse_retriever(),
            memory=self.memory,
            return_source_documents=True,
            verbose=False
        )

    def process_query(self, query):
        """Process a user query and return an answer"""
        try:
            # Check if this is a general cooking question that might need special handling
            general_cooking_keywords = [
                "substitute", "alternative", "vegan", "vegetarian", "instead of",
                "replace", "substitution", "dairy-free", "gluten-free", "how to",
                "technique", "method", "tip", "trick", "best way", "why", "what is",
                "difference between", "when to use", "how do you", "can you",
                "explain", "clarify", "doubt", "question about", "help with",
                "allergy", "intolerance", "dietary", "nutrition", "healthy",
                "cooking time", "temperature", "ingredient", "flavor", "texture",
                "equipment", "tool", "utensil", "knife", "pan", "oven", "stove"
            ]
            
            is_general_question = any(keyword in query.lower() for keyword in general_cooking_keywords)
            
            if is_general_question:
                # For general cooking questions, use diverse retriever and comprehensive prompt
                enhanced_query = f"{self.system_prompt}\n\nUser Question: {query}\n\nPlease provide a comprehensive answer about cooking techniques, methods, substitutions, and general culinary knowledge, even if not specifically found in the recipe database. Use your expertise to give practical, helpful information."
                result = self.general_qa_chain({"question": enhanced_query})
            else:
                # For specific recipe questions, use standard approach
                enhanced_query = f"{self.system_prompt}\n\nUser Question: {query}"
                result = self.qa_chain({"question": enhanced_query})
            
            # Extract the answer
            answer = result.get("answer", "I couldn't find an answer to your question.")
            
            # Get source documents for context
            source_docs = result.get("source_documents", [])
            
            # Format the response with source information
            response = answer
            
            if source_docs:
                response += "\n\n**Sources:**\n"
                for i, doc in enumerate(source_docs[:3], 1):  # Show top 3 sources
                    recipe_name = doc.metadata.get("recipe_name", "Unknown Recipe")
                    response += f"{i}. {recipe_name}\n"
            
            return response
            
        except Exception as e:
            return f"Error processing your question: {str(e)}"