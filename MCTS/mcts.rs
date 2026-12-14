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

impl Node {
	pub fn expand(&mut self) {
		// Implement the logic to generate child nodes based on the current game state
		// For example, you can generate all possible moves and create new nodes for each move
		// Add the new child nodes to self.children
		self.is_expanded = true;
	}

	pub fn simulate(&self) -> f64 {
		// Implement the simulation logic here
		// This could involve playing out a random game from the current state and returning a reward value
		// For example, return 1.0 for a win, 0.0 for a loss, and 0.5 for a draw
	}

	pub fn select_best_child(&self) -> usize {
		let mut best_child_idx = 0;
		let mut best_ucb_value = f64::NEG_INFINITY;

		for &child_idx in &self.children {
			let child_node = &nodes[child_idx];
			if child_node.ucb_value > best_ucb_value {
				best_ucb_value = child_node.ucb_value;
				best_child_idx = child_idx;
			}
		}

		best_child_idx
	}

	pub fn get_parent_visit_count(&self) -> usize {
		// Implement logic to retrieve the parent's visit count
	}
	// update the ucb 
	pub fn ucb_update(&mut self) {
	if self.visit_count == 0 {
		self.ucb_value = f64::INFINITY; // Assign a high value for unvisited nodes
	} else {
		let parent_visit_count = self.get_parent_visit_count(); // Implement this method to get the parent's visit count
		let exploitation = self.total_value / self.visit_count as f64;
		let exploration = (2.0 * (parent_visit_count as f64).ln() / self.visit_count as f64).sqrt();
		self.ucb_value = exploitation + exploration;
	}
}
}
