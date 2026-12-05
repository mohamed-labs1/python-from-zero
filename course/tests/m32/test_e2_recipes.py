import pytest
from sqlalchemy import create_engine, func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from pfz.testing import load

ex = load("m32.e2_recipes")


@pytest.fixture
def engine():
    e = create_engine("sqlite://")
    ex.Base.metadata.create_all(e)
    return e


@pytest.fixture
def session(engine):
    with Session(engine) as s:
        ex.add_recipe(s, "Pancakes", 20, ["flour", "egg", "milk"])
        ex.add_recipe(s, "Omelette", 10, ["Egg", " butter ", "cheese"])
        ex.add_recipe(s, "Toast", 5, ["bread", "butter"])
        ex.add_recipe(s, "Cheese toast", 8, ["bread", "cheese", "BUTTER"])
        s.commit()
        yield s


def test_the_tables_exist(engine):
    assert {"recipes", "ingredients", "recipe_ingredients"} <= set(
        inspect(engine).get_table_names()
    )


def test_add_recipe_returns_the_saved_recipe(engine):
    with Session(engine) as s:
        r = ex.add_recipe(s, "Soup", 30, ["Leek ", "potato"])
        assert isinstance(r, ex.Recipe) and r.id is not None
        assert r.title == "Soup" and r.minutes == 30
        assert sorted(i.name for i in r.ingredients) == ["leek", "potato"]


def test_ingredients_are_stored_once(session):
    names = sorted(session.scalars(select(ex.Ingredient.name)))
    assert names == ["bread", "butter", "cheese", "egg", "flour", "milk"]


def test_relationships_work_both_ways(session):
    butter = session.scalar(select(ex.Ingredient).where(ex.Ingredient.name == "butter"))
    assert sorted(r.title for r in butter.recipes) == ["Cheese toast", "Omelette", "Toast"]


def test_a_title_can_only_be_used_once(session):
    with pytest.raises(ValueError):
        ex.add_recipe(session, "Toast", 3, ["bread"])


def test_names_are_unique_in_the_database_too(engine):
    with Session(engine) as s:
        s.add_all([ex.Ingredient(name="salt"), ex.Ingredient(name="salt")])
        with pytest.raises(IntegrityError):
            s.flush()


def test_recipes_with_an_ingredient(session):
    assert ex.recipes_with(session, " BUTTER") == ["Cheese toast", "Omelette", "Toast"]
    assert ex.recipes_with(session, "egg") == ["Omelette", "Pancakes"]
    assert ex.recipes_with(session, "saffron") == []


def test_quick_recipes(session):
    assert ex.quick(session, 10) == ["Toast", "Cheese toast", "Omelette"]
    assert ex.quick(session, 4) == []


def test_can_make(session):
    assert ex.can_make(session, {"bread", "butter"}) == ["Toast"]
    assert ex.can_make(session, {"bread", "Butter", "cheese", "egg"}) == [
        "Cheese toast",
        "Omelette",
        "Toast",
    ]
    assert ex.can_make(session, set()) == []


def test_data_survives_in_a_new_session(engine, session):
    with Session(engine) as fresh:
        assert fresh.scalar(select(func.count()).select_from(ex.Recipe)) == 4
