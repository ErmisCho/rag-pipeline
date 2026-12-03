package gist

import org.scalatest.funsuite.AnyFunSuite

class RulesSpec extends AnyFunSuite {
  private val ok = VideoFields("a", "Title", Some(10), transcriptComplete = true, cleanedTranscript = "words")

  test("id rule") {
    assert(Rules.idPresent(ok).isEmpty)
    assert(Rules.idPresent(ok.copy(id = "")).contains("id missing"))
    assert(Rules.idPresent(ok.copy(id = null)).contains("id missing"))
  }
  test("title rule") {
    assert(Rules.titlePresent(ok).isEmpty)
    assert(Rules.titlePresent(ok.copy(title = "   ")).contains("title empty"))
  }
  test("duration rule") {
    assert(Rules.durationValid(ok).isEmpty)
    assert(Rules.durationValid(ok.copy(durationSeconds = None)).isEmpty)
    assert(Rules.durationValid(ok.copy(durationSeconds = Some(0))).isEmpty)
    assert(Rules.durationValid(ok.copy(durationSeconds = Some(-1))).contains("duration negative"))
  }
  test("transcript rule") {
    assert(Rules.transcriptPresent(ok).isEmpty)
    assert(Rules.transcriptPresent(ok.copy(transcriptComplete = false, cleanedTranscript = "")).isEmpty)
    assert(Rules.transcriptPresent(ok.copy(cleanedTranscript = "")).contains("complete transcript empty"))
  }
  test("check returns the first failing reason") {
    assert(Rules.check(ok).isEmpty)
    assert(Rules.check(ok.copy(id = "", title = "")).contains("id missing"))
  }
}
