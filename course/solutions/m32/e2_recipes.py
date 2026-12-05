"""Reference solution for m32-e2: Recipes with SQLAlchemy."""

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
    title: Mapped[str] = mapped_column(String(200), unique=True)
    minutes: Mapped[int]
    ingredients: Mapped[list["Ingredient"]] = relationship(
        secondary=recipe_ingredients, back_populates="recipes"
    )


class Ingredient(Base):
    __tablename__ = "ingredients"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    recipes: Mapped[list[Recipe]] = relationship(
        secondary=recipe_ingredients, back_populates="ingredients"
    )


def _tidy(name: str) -> str:
    return name.strip().lower()


def add_recipe(session: Session, title: str, minutes: int, ingredients: list[str]) -> Recipe:
    if session.scalar(select(Recipe.id).where(Recipe.title == title)) is not None:
        raise ValueError(f"there is already a recipe called {title!r}")
    recipe = Recipe(title=title, minutes=minutes)
    for name in dict.fromkeys(_tidy(n) for n in ingredients):  # drop repeats, keep the order
        ingredient = session.scalar(select(Ingredient).where(Ingredient.name == name))
        if ingredient is None:
            ingredient = Ingredient(name=name)
            session.add(ingredient)
        recipe.ingredients.append(ingredient)
    session.add(recipe)
    session.flush()  # sends the INSERTs now, so the recipe gets its id
    return recipe


def recipes_with(session: Session, ingredient: str) -> list[str]:
    query = (
        select(Recipe.title)
        .join(Recipe.ingredients)
        .where(Ingredient.name == _tidy(ingredient))
        .order_by(Recipe.title)
    )
    return list(session.scalars(query))


def quick(session: Session, max_minutes: int) -> list[str]:
    query = (
        select(Recipe.title)
        .where(Recipe.minutes <= max_minutes)
        .order_by(Recipe.minutes, Recipe.title)
    )
    return list(session.scalars(query))


def can_make(session: Session, pantry: set[str]) -> list[str]:
    have = {_tidy(p) for p in pantry}
    return sorted(
        r.title for r in session.scalars(select(Recipe)) if {i.name for i in r.ingredients} <= have
    )


if __name__ == "__main__":
    engine = create_engine("sqlite:///recipes.db", echo=True)  # echo prints every SQL statement
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        if not session.scalar(select(Recipe)):
            add_recipe(session, "Pancakes", 20, ["flour", "egg", "milk"])
            add_recipe(session, "Omelette", 10, ["egg", "butter", "cheese"])
            session.commit()
        print(recipes_with(session, "egg"))
