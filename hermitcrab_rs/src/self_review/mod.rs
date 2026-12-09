//! Append-only study sessions over the graduated, frozen school brain.
mod homework;
mod judge;
mod loop_engine;
mod oriented_causal;
mod role_projection;
mod science_corpus;
mod split;
mod svo_miner;
mod teacher;

use crate::domain_mining::{
    cohesion::{mine, Graph},
    controller::Controller,
    lexicon::{SelfMinedLexicon, TokenView},
    sandbox,
};
use crate::school_grade1::TextbookMemoryOrgan1;
use crate::school_grade4::{graduate_grade1_to_4, room_rotation, Grade4Frozen};

pub(crate) fn run() -> Result<(), Box<dyn std::error::Error>> {
    let started = std::time::Instant::now();
    let gradient = [
        split::gradient_error(),
        Grade4Frozen::review_gradient(),
        room_rotation::check_bridge_gradient(),
        role_projection::gradient_error(),
        oriented_causal::gradient_error(),
    ];
    println!(
        "[SR gradients] V-split={:.3e} causal={:.3e} Cayley={:.3e} role projection={:.3e} hemisphere={:.3e}",
        gradient[0], gradient[1], gradient[2], gradient[3], gradient[4]
    );
    if !gradient.into_iter().all(|x| x.is_finite() && x < 1e-7) {
        return Err("self-review finite-difference gate failed".into());
    }
    let frozen = graduate_grade1_to_4(false)?;
    let original = frozen.memory().clone();
    let science = science_corpus::ScienceCorpus::load(frozen.memory())?;
    let corpus = science.with_commonsense()?;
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
