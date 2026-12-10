//! Append-only study sessions over the graduated, frozen school brain.
mod homework;
mod judge;
mod loop_engine;
pub(crate) mod oriented_causal;
pub(crate) mod physical_sensory;
pub(crate) mod review_head;
pub(crate) mod review_math;
pub(crate) mod review_reading;
mod role_projection;
pub(crate) mod science_corpus;
mod split;
mod svo_miner;
pub(crate) mod teacher;

use crate::domain_mining::{
    cohesion::{mine, Graph},
    controller::Controller,
    lexicon::{SelfMinedLexicon, TokenView},
    sandbox,
};
use crate::school_grade1::TextbookMemoryOrgan1;
use crate::school_grade4::{graduate_grade1_to_4, room_rotation, Grade4Frozen};

pub(crate) fn run(curriculum_only: bool) -> Result<(), Box<dyn std::error::Error>> {
    let started = std::time::Instant::now();
    let gradient = [
        split::gradient_error(),
        Grade4Frozen::review_gradient(),
        room_rotation::check_bridge_gradient(),
        role_projection::gradient_error(),
        oriented_causal::gradient_error(),
        review_reading::gradient_error(),
        review_math::gradient_error(),
        physical_sensory::gradient_error(),
    ];
    println!(
        "[SR gradients] V-split={:.3e} causal={:.3e} Cayley={:.3e} role projection={:.3e} hemisphere={:.3e}",
        gradient[0], gradient[1], gradient[2], gradient[3], gradient[4]
    );
    println!(
        "[SR subject gradients] reading={:.3e} math={:.3e}",
        gradient[5], gradient[6]
    );
    println!("[PHYS gradient] {:.3e}", gradient[7]);
    if !gradient.into_iter().all(|x| x.is_finite() && x < 1e-7) {
        return Err("self-review finite-difference gate failed".into());
    }
    let frozen = graduate_grade1_to_4(false)?;
    let original = frozen.memory().clone();
    let science = science_corpus::ScienceCorpus::load(frozen.memory())?;
    let corpus = science.with_commonsense()?;
    let tagger = jieba_rs::Jieba::new();
    let organ = review_reading::ReviewOrgan3::build(
        frozen.review_affect(),
        &tagger,
        corpus.memory.rooms.iter().enumerate().map(|(i, r)| {
            (
                corpus.attitude_book(i, frozen.review_book_group(i)),
                corpus.group(i),
                r.text.as_str(),
            )
        }),
    )?;
    use crate::school_grade4::curriculum;
    let reading = review_reading::ReviewReading::teach(
        organ,
        tagger,
        curriculum::READING_STORIES,
        curriculum::READING_DEV,
    );
    let mathematics =
        review_math::ReviewMath::teach(curriculum::PROBLEMS, curriculum::DIVISION_ROLES)?;
    if curriculum_only {
        frozen.verify_mining(&original)?;
        println!("[SR Curriculum only] No sealed exam scored");
        return Ok(());
    }
    let lex = SelfMinedLexicon::mine(corpus.memory.rooms.iter().map(|r| r.text.as_str()));
    let view = TokenView::build(&corpus.memory, &lex);
    let graph = Graph::macro_graph(&corpus.memory, &view, &lex.paradigms(&view));
    let controller = Controller::new(&graph, mine(&graph).0);
    let domains = homework::HomeworkGenerator {
        graph: &graph,
        controller: &controller,
        lexicon: &lex,
    };
    let mut toy = TextbookMemoryOrgan1::new(0x444d);
    for &line in sandbox::LINES {
        toy.store_lesson_line(line);
    }
    let toy_lex = SelfMinedLexicon::mine(toy.rooms.iter().map(|r| r.text.as_str()));
    let toy_view = TokenView::build(&toy, &toy_lex);
    let toy_graph = Graph::macro_graph(&toy, &toy_view, &toy_lex.paradigms(&toy_view));
    let toy_controller = Controller::new(&toy_graph, mine(&toy_graph).0);
    let sandbox = homework::HomeworkGenerator {
        graph: &toy_graph,
        controller: &toy_controller,
        lexicon: &toy_lex,
    };
    loop_engine::run(
        &frozen,
        &corpus,
        &science,
        &domains,
        &sandbox,
        &teacher::AutomatedTeacher,
        (&reading, &mathematics),
    )?;
    frozen.verify_mining(&original)?;
    println!("[SR freeze] original floors/cells/SO(3)/physical rooms/Organ 1: 0.0000000000");
    println!("[SR total] {:.3}s", started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn review_v_split_gradient_is_finite_and_accurate() {
        assert!(super::split::gradient_error() < 1e-7);
    }
}
