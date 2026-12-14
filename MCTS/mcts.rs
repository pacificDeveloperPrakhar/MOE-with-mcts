pub struct Node
{
	pub id:usize,
	pub mut is_simulated:bool,
	pub fen:String,
	pub mut visit_count:usize,
	pub mut ucb_value:f64,
	pub mut total_value:f64,
	pub mut children:Vec<usize>,
	pub mut is_expanded:bool,
}

pub nodes:Vec<Node> = LazyLock::new(|| Vec::new());

pub fn mcts_search(root_idx:usize) -> usize
{
	if root_idx >= nodes.len() {
		panic!("Root index out of bounds");
	}
	// expansion phase
	if root_node.is_expanded == false {
		root_node.expand();
	}
	// simulation phase
	let mut root_node = &mut nodes[root_idx];
	if  root_node.is_simulated == false {
		let reward = root_node.simulate();
		root_node.visit_count += 1;
		root_node.total_value += reward // Assuming a win for the simulated node
		root_node.ucb_update();
		root_node.is_simulated = true;
		return reward;
	}
	else {
		// selection phase
		let best_child_idx = root_node.select_best_child();
		let reward = mcts_search(best_child_idx);
		root_node.visit_count += 1;
		root_node.total_value += reward;
		root_node.ucb_update();
		return reward;
	}
}