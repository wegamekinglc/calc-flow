use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

type Counts = BTreeMap<String, usize>;
type SharedCounts = Rc<RefCell<Counts>>;

thread_local! {
    static ACTIVE: RefCell<Option<SharedCounts>> = const { RefCell::new(None) };
}

pub(crate) struct Observer(SharedCounts);

impl Observer {
    pub(crate) fn start() -> Self {
        let counts = Rc::default();
        ACTIVE.with(|active| {
            assert!(active.borrow().is_none());
            *active.borrow_mut() = Some(Rc::clone(&counts));
        });
        Self(counts)
    }

    pub(crate) fn snapshot(&self) -> Counts {
        self.0.borrow().clone()
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        ACTIVE.with(|active| {
            active.borrow_mut().take();
        });
    }
}

pub(super) fn record(node_id: &str) {
    ACTIVE.with(|active| {
        if let Some(counts) = active.borrow().as_ref() {
            *counts.borrow_mut().entry(node_id.into()).or_default() += 1;
        }
    });
}
