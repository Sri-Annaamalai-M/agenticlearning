import pandas as pd
from langchain.docstore.document import Document

def preprocess_data(file_path, file_type="csv"):
    print(f"Starting preprocessing for {file_path}")
    try:
        if file_type == "csv":
            print(f"Reading CSV file: {file_path}")
            df = pd.read_csv(file_path)
            print(f"CSV loaded with {len(df)} rows")
        else:
            raise ValueError("Unsupported file type. Use 'csv'.")

        documents = []
        for idx, row in df.iterrows():
            try:
                # Determine recipe name
                recipe_name = (
                    row.get("TranslatedRecipeName") or
                    row.get("RecipeName") or
                    row.get("recipe_name") or
                    "Unknown Recipe"
                )
                print(f"Processing row {idx + 1}: {recipe_name}")

                # Determine meal type
                meal_type = (
                    row.get("Cuisine") or
                    row.get("Course") or
                    row.get("cuisine_path") or
                    "Unknown"
                )

                # Determine ingredients
                ingredients = (
                    row.get("TranslatedIngredients") or
                    row.get("Ingredients") or
                    row.get("ingredients") or
                    row.get("Cleaned-Ingredients") or
                    ""
                )
                if isinstance(ingredients, list):
                    ingredients = ", ".join(ingredients)
                elif pd.isna(ingredients):
                    ingredients = ""
                print(f"Ingredients for {recipe_name}: {ingredients}")

                # Determine instructions
                instructions = (
                    row.get("TranslatedInstructions") or
                    row.get("Instructions") or
                    row.get("directions") or
                    ""
                )
                if isinstance(instructions, list):
                    instructions_text = " ".join([f"Step {i+1}: {step.strip()}" for i, step in enumerate(instructions)])
                elif isinstance(instructions, str):
                    instructions_text = " ".join([f"Step {i+1}: {step.strip()}" for i, step in enumerate(instructions.split(";"))])
                else:
                    instructions_text = ""
                print(f"Instructions for {recipe_name}: {instructions_text[:100]}...")

                # Enhanced content with cooking techniques and ingredient details
                content = f"""Recipe: {recipe_name}
Meal Type: {meal_type}
Ingredients: {ingredients}
Instructions: {instructions_text}

Cooking Information:
- This recipe uses ingredients like: {ingredients}
- Cooking techniques involved: {extract_cooking_techniques(instructions_text)}
- Ingredient categories: {categorize_ingredients(ingredients)}
- Potential substitutions: {suggest_substitutions(ingredients)}"""

                metadata = {
                    "recipe_name": recipe_name,
                    "meal_type": meal_type,
                    "source": file_path,
                    "ingredients": ingredients,
                    "cooking_techniques": extract_cooking_techniques(instructions_text)
                }
                documents.append(Document(page_content=content, metadata=metadata))
            except Exception as e:
                print(f"Error processing row {idx + 1} in {file_path}: {str(e)}")
                continue

        print(f"Created {len(documents)} documents from {file_path}")
        return documents
    except Exception as e:
        print(f"Error in preprocess_data for {file_path}: {str(e)}")
        raise

def extract_cooking_techniques(instructions):
    """Extract cooking techniques from instructions"""
    techniques = []
    technique_keywords = [
        "boil", "simmer", "fry", "sauté", "bake", "roast", "grill", "steam", 
        "blend", "mix", "stir", "whisk", "fold", "knead", "dice", "chop",
        "mince", "grate", "peel", "slice", "marinate", "season", "reduce"
    ]
    
    if instructions:
        instructions_lower = instructions.lower()
        for technique in technique_keywords:
            if technique in instructions_lower:
                techniques.append(technique)
    
    return ", ".join(techniques) if techniques else "basic cooking"

def categorize_ingredients(ingredients):
    """Categorize ingredients for better substitution suggestions"""
    categories = {
        "dairy": ["milk", "cream", "cheese", "butter", "yogurt", "sour cream"],
        "proteins": ["chicken", "beef", "pork", "fish", "tofu", "beans", "eggs"],
        "vegetables": ["onion", "garlic", "tomato", "carrot", "spinach", "bell pepper"],
        "grains": ["rice", "pasta", "bread", "flour", "oats"],
        "fats": ["oil", "butter", "olive oil", "vegetable oil"],
        "seasonings": ["salt", "pepper", "herbs", "spices"]
    }
    
    found_categories = []
    if ingredients:
        ingredients_lower = ingredients.lower()
        for category, items in categories.items():
            if any(item in ingredients_lower for item in items):
                found_categories.append(category)
    
    return ", ".join(found_categories) if found_categories else "various ingredients"

def suggest_substitutions(ingredients):
    """Suggest common substitutions for ingredients"""
    substitutions = {
        "cream": "coconut milk, cashew cream, almond milk, soy milk",
        "milk": "almond milk, soy milk, oat milk, coconut milk",
        "butter": "olive oil, coconut oil, vegan butter, applesauce (for baking)",
        "eggs": "flax eggs, chia eggs, banana, applesauce (for binding)",
        "cheese": "nutritional yeast, vegan cheese, tofu",
        "meat": "tofu, tempeh, seitan, beans, lentils"
    }
    
    suggestions = []
    if ingredients:
        ingredients_lower = ingredients.lower()
        for ingredient, substitutes in substitutions.items():
            if ingredient in ingredients_lower:
                suggestions.append(f"{ingredient}: {substitutes}")
    
    return "; ".join(suggestions) if suggestions else "standard ingredients used"