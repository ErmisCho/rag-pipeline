"""Logic test: no database. Feeds in-memory rows to the append step and checks re-runs add nothing."""
import bronze


def rows(spark, *pairs):
    return spark.createDataFrame([(i, r, f"title {i}") for i, r in pairs], "id string, rev long, title string")


def test_rerun_appends_nothing_and_a_change_appends_one_row(spark, tmp_path):
    path = str(tmp_path / "videos")
    first = rows(spark, ("a", 1), ("b", 2), ("c", 3))

    assert bronze.append_new(spark, first, path) == 3
    assert bronze.append_new(spark, first, path) == 0          # same input again: nothing new
    assert bronze.watermark(spark, path) == 3

    changed = rows(spark, ("b", 2), ("c", 3), ("b", 4))          # overlap re-read + video b changed
    assert bronze.append_new(spark, changed, path) == 1
    table = spark.read.format("delta").load(path)
    assert table.count() == 4                                    # bronze keeps b's old and new version
    assert sorted(r.rev for r in table.where("id = 'b'").collect()) == [2, 4]


def test_watermark_of_missing_table_is_zero(spark, tmp_path):
    assert bronze.watermark(spark, str(tmp_path / "nothing")) == 0
