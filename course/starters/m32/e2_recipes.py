"""Exercise m32-e2: Recipes with SQLAlchemy

An ORM (object-relational mapper) lets you work with database rows as Python objects.
Model recipes and their ingredients with SQLAlchemy. A recipe has many ingredients and an
ingredient is in many recipes: a *many-to-many* relationship, stored in a link table,
`recipe_ingredients`, which is written for you below.

1. Finish the models. `Recipe` has `title` (unique) and `minutes`; `Ingredient` has `name`
   (unique). Add `Recipe.ingredients` and `Ingredient.recipes`: relationships to each other
   through the link table, using `relationship(secondary=recipe_ingredients, back_populates=...)`.
2. `add_recipe(session, title, minutes, ingredients)` adds a recipe and returns it.
   Ingredient names are stored in lowercase with surrounding spaces removed, and an
   ingredient that already exists is reused, never stored twice. If the title is already
   taken, raise `ValueError`.
3. `recipes_with(session, ingredient)`: titles of the recipes that use the ingredient, A to Z
   (tidy the name the same way first).
4. `quick(session, max_minutes)`: titles of the recipes that take at most `max_minutes`,
   quickest first, ties A to Z.
5. `can_make(session, pantry)`: titles of the recipes whose ingredients are all in `pantry`, a
   set of names, A to Z.

The functions use the session they're given and don't commit: the caller decides when a
piece of work is finished. Let the database do the searching with `select(...)` queries, except
in `can_make`, where looping over the recipes in Python is fine.

Check your work:  uv run pfz check m32-e2
"""

from sqlalchemy import Column, ForeignKey, String, Table, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship


class Base(DeclarativeBase):
    pass


recipe_ingredients = Table(
    "recipe_ingredients",
    Base.metadata,
    Column("recipe_id", ForeignKey("recipes.id"), primary_key=True),
    Column("ingredient_id", ForeignKey("ingredients.id"), primary_key=True),
)


class Recipe(Base):
    __tablename__ = "recipes"
    id: Mapped[int] = mapped_column(primary_key=True)
    # Add: title (unique), minutes, and ingredients


class Ingredient(Base):
    __tablename__ = "ingredients"
    id: Mapped[int] = mapped_column(primary_key=True)
    # Add: name (unique), and recipes


def add_recipe(session: Session, title: str, minutes: int, ingredients: list[str]) -> Recipe:
    raise NotImplementedError("write add_recipe")


def recipes_with(session: Session, ingredient: str) -> list[str]:
    raise NotImplementedError("write recipes_with")


def quick(session: Session, max_minutes: int) -> list[str]:
    raise NotImplementedError("write quick")


def can_make(session: Session, pantry: set[str]) -> list[str]:
    raise NotImplementedError("write can_make")


if __name__ == "__main__":
    engine = create_engine("sqlite:///recipes.db", echo=True)  # echo prints every SQL statement
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        if not session.scalar(select(Recipe)):
            add_recipe(session, "Pancakes", 20, ["flour", "egg", "milk"])
            add_recipe(session, "Omelette", 10, ["egg", "butter", "cheese"])
            session.commit()
        print(recipes_with(session, "egg"))
